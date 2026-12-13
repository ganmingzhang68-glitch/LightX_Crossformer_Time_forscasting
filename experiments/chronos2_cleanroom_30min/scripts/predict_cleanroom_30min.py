#!/usr/bin/env python3
"""开箱即用推理脚本：Model_U_30min (Chronos-2 LoRA) + V2 三态门控与不确定性衰减。

用法示例：
1. 仅校输入格式与工况判定（无需 GPU 或下载大模型）：
   python scripts/predict_cleanroom_30min.py --input sample_30min.parquet --dry-run-schema

2. 使用仓库内置 4.7 MB LoRA 权重执行未来 48 小时（96 步 × 30min）推理：
   python scripts/predict_cleanroom_30min.py --input sample_30min.parquet --output forecast.csv

3. 若线上同时有最新 10min / 实时传感器读数（例如 -18.4 mBar），传入 --realtime-p0 消除 15 分钟滞后：
   python scripts/predict_cleanroom_30min.py --input sample_30min.parquet --realtime-p0 -18.4 --output forecast.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BUNDLE_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from features import INPUT_FEATURES, observed_col_name  # noqa: E402
from regime_blend_v2 import apply_single_policy_to_sample  # noqa: E402
from regime_gated_blend import SEGMENTS_30M, classify_regime  # noqa: E402
from run_baseline import assert_regular_grid, drop_observed_columns, last_valid_value  # noqa: E402

TARGET = "洁净室压力(mBar)"
CONTEXT_POINTS = 48
HORIZON_POINTS = 96
DEFAULT_MODEL_DIR = BUNDLE_DIR / "artifacts" / "Model_U_30min" / "finetuned-ckpt"
DEFAULT_POLICY_PATH = BUNDLE_DIR / "artifacts" / "blend_policy_v2.json"


def load_and_prepare_context(
    input_path: Path,
    segment_id: str | None = None,
    context_points: int = CONTEXT_POINTS,
) -> tuple[pd.DataFrame, dict, float, pd.Timedelta]:
    """读取 CSV/Parquet 输入表，校验 17 特征与 30min 规则网格，截取末端 48 步上下文。"""
    suffix = input_path.suffix.lower()
    if suffix == ".parquet":
        frame = pd.read_parquet(input_path)
    elif suffix == ".csv":
        frame = pd.read_csv(input_path)
    else:
        raise ValueError(f"仅支持 .parquet 或 .csv 输入文件，收到: {input_path}")

    if "timestamp" not in frame.columns:
        raise ValueError("输入文件缺少必需列: timestamp")
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_localize(None)

    if "item_id" not in frame.columns:
        frame["item_id"] = input_path.stem
    if "segment_id" in frame.columns:
        if segment_id is not None:
            frame = frame[frame["segment_id"].astype(str) == segment_id].copy()
        else:
            last_sid = str(frame.sort_values("timestamp")["segment_id"].iloc[-1])
            frame = frame[frame["segment_id"].astype(str) == last_sid].copy()
        if frame.empty:
            raise ValueError(f"未找到有效 segment_id={segment_id} 的数据行")

    frame = frame.sort_values("timestamp").reset_index(drop=True)
    missing = [col for col in INPUT_FEATURES if col not in frame.columns]
    if missing:
        raise ValueError(f"输入文件缺少以下 17 红框特征列: {missing}")

    if "setpoints_available" not in frame.columns:
        frame["setpoints_available"] = 1.0

    freq = assert_regular_grid(frame["timestamp"])
    if freq != pd.Timedelta("30min"):
        raise ValueError(f"期望 30min 等间隔时间网格，实际检测到: {freq}")

    if len(frame) < context_points:
        raise ValueError(f"至少需要 {context_points} 步（24 小时）30min 历史数据，当前仅 {len(frame)} 步")

    context = frame.tail(context_points).copy().reset_index(drop=True)
    p0_30m = last_valid_value(context, TARGET)
    if p0_30m is None:
        raise ValueError(f"最后 {context_points} 步内目标列 {TARGET} 全为缺失，无法构造 Persistence 锚点")

    regime = classify_regime(context, TARGET, freq)
    return context, regime, float(p0_30m), freq


def build_effective_weights_vector(
    regime_3: str,
    q10: np.ndarray,
    q90: np.ndarray,
    policy_cfg: dict,
) -> np.ndarray:
    """计算未来 96 步每一步经过三态门控 + q90-q10 不确定性衰减后的实际模型权重。"""
    w_map = policy_cfg["weights"].get(regime_3) or policy_cfg["weights"].get("global")
    unc = policy_cfg.get("uncertainty", {})
    alpha = float(unc.get("alpha", 0.0))
    iqr_ref = float(unc.get("iqr_ref", 10.0))

    if alpha > 0.0:
        iqr = np.maximum(q90 - q10, 0.0)
        conf = 1.0 / (1.0 + alpha * (iqr / max(iqr_ref, 1e-6)) ** 2)
    else:
        conf = np.ones(len(q50 := q90), dtype=np.float64)
        del q50

    w_eff = np.zeros(len(q90), dtype=np.float64)
    for seg_name, a, b in SEGMENTS_30M:
        w = float(w_map[seg_name]) if w_map else 1.0
        w_eff[a:b] = w * conf[a:b]
    return w_eff


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="30min 历史传感器文件（.parquet 或 .csv）")
    p.add_argument("--segment-id", default=None, help="若含多个 segment_id，可指定要推理的段（默认取最后一段）")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR, help="LoRA 微调权重目录（默认内置 Model_U_30min）")
    p.add_argument("--policy", type=Path, default=DEFAULT_POLICY_PATH, help="V2 门控策略 JSON 路径")
    p.add_argument(
        "--realtime-p0",
        type=float,
        default=None,
        help="可选：传入线上最新 10min / 实时洁净室压力值(mBar)，自动启用 realtime_10m_anchor 策略消除 15min 滞后",
    )
    p.add_argument("--device", default="cpu", help="推理设备：cpu 或 cuda")
    p.add_argument(
        "--local-files-only",
        action="store_true",
        help="仅使用本地缓存的 amazon/chronos-2 基座权重（离线环境可传）",
    )
    p.add_argument("--dry-run-schema", action="store_true", help="仅校验输入格式与因果工况，不加载模型")
    p.add_argument("--output", type=Path, default=None, help="可选：保存逐 30min 预测结果（.csv 或 .json）")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    context, regime, p0_30m, freq = load_and_prepare_context(args.input, segment_id=args.segment_id)
    policy_bundle = json.loads(args.policy.read_text(encoding="utf-8"))

    if args.realtime_p0 is not None:
        anchor_mode = "realtime_10m_anchor"
        anchor_p0 = float(args.realtime_p0)
    else:
        anchor_mode = policy_bundle.get("default_anchor_mode", "public_30m_anchor")
        anchor_p0 = p0_30m

    policy_cfg = dict(policy_bundle["policies"][anchor_mode])
    origin_ts = context["timestamp"].iloc[-1]
    host = str(context["item_id"].iloc[-1])

    print(
        f"[SCHEMA_OK] host={host} origin={origin_ts} freq={freq} "
        f"regime_3={regime['regime_3']} (fan_on_2h={regime['fan_on_2h']:.2f}, "
        f"fan_hz_2h={regime['fan_hz_2h']:.2f}, ctx_std_6h={regime['ctx_std_6h']:.2f}) "
        f"anchor_mode={anchor_mode} anchor_p0={anchor_p0:.3f}",
        flush=True,
    )
    if args.dry_run_schema:
        return 0

    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained(
        str(args.model),
        device_map=args.device,
        local_files_only=args.local_files_only,
    )
    model_ctx = drop_observed_columns(context)
    # Chronos2 输入仅需 item_id, timestamp, target 与历史协变量，剔除辅助段标记
    if "segment_id" in model_ctx.columns:
        model_ctx = model_ctx.drop(columns=["segment_id"])

    pred_df = pipeline.predict_df(
        model_ctx,
        prediction_length=HORIZON_POINTS,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="item_id",
        timestamp_column="timestamp",
        target=[TARGET],
        batch_size=1,
    )
    pred_df["timestamp"] = pd.to_datetime(pred_df["timestamp"], utc=True).dt.tz_localize(None)
    pred_t = pred_df[pred_df["target_name"] == TARGET].sort_values("timestamp").reset_index(drop=True)

    q10 = pred_t["0.1"].to_numpy(dtype=np.float64)
    q50 = pred_t["0.5"].to_numpy(dtype=np.float64)
    q90 = pred_t["0.9"].to_numpy(dtype=np.float64)

    # 构造与 apply_single_policy_to_sample 兼容的样本字典执行精确门控融合
    sample = {
        "regime_3": regime["regime_3"],
        policy_cfg["anchor_key"]: anchor_p0,
        policy_cfg["pred_key"]: q50,
        "m30_q10": q10,
        "m30_q90": q90,
    }
    yhat_gated = apply_single_policy_to_sample(sample, policy_cfg)
    w_eff = build_effective_weights_vector(regime["regime_3"], q10, q90, policy_cfg)

    out_df = pd.DataFrame(
        {
            "item_id": host,
            "origin": origin_ts,
            "timestamp": pred_t["timestamp"],
            "step": np.arange(1, len(pred_t) + 1),
            "regime_3": regime["regime_3"],
            "anchor_mode": anchor_mode,
            "anchor_p0": anchor_p0,
            "raw_q10": q10,
            "raw_q50": q50,
            "raw_q90": q90,
            "effective_weight": w_eff,
            "yhat_gated": yhat_gated,
        }
    )

    print(
        f"[FORECAST] 1h_mean={yhat_gated[:2].mean():.3f} | "
        f"6h_mean={yhat_gated[:12].mean():.3f} (range [{yhat_gated[:12].min():.2f}, {yhat_gated[:12].max():.2f}]) | "
        f"24h_mean={yhat_gated[:48].mean():.3f} | 48h_mean={yhat_gated.mean():.3f}",
        flush=True,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.suffix.lower() == ".json":
            args.output.write_text(
                out_df.to_json(orient="records", force_ascii=False, date_format="iso", indent=2),
                encoding="utf-8",
            )
        else:
            out_df.to_csv(args.output, index=False, encoding="utf-8-sig")
        print(f"[SAVED] {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
