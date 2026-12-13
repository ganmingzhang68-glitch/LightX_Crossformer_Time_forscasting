#!/usr/bin/env python3
"""Chronos-2 工况门控 + 分步长 Persistence 收缩融合（严格零泄漏验证拟合 + 跨机台盲测）。

设计原则：
1. 严格因果工况判定：仅使用预测起点 origin 及之前（默认最近 2 小时与最近 6 小时）的输入上下文观测特征：
   - `idle`（停机/待机态）：末 2 小时 `风机运行` 均值 < 0.5 或 `风频(Hz)` 均值 < 5.0；
   - `active_steady`（稳态运行态）：非停机，且末 6 小时目标压力标准差 < 5.0 mBar；
   - `active_trans`（切工况/高波动运行态）：非停机，且末 6 小时目标压力标准差 >= 5.0 mBar。
   同时支持两态简版（`idle` vs `active`）与无门控纯分步长收缩（`global`）。
2. 分步长收缩公式（按 30min 公共评估网格步数分段：0-1h / 1-6h / 6-24h / 24-48h）：
     y_blend(t) = w(regime, segment(t)) * y_model(t) + (1 - w(regime, segment(t))) * p0
   其中 w in [0, 1] 仅在训练机时间留出验证段（input_start >= val_start_after）上最小化 MAE 拟合，
   并通过按机台留一交叉验证（LOHO-CV）校验泛化稳健性，绝不触碰外部测试机。
3. 导出可直接用于生产的 `blend_policy.json`，并在严格隔离测试机上完成一次性盲测对比。
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from features import observed_col_name  # noqa: E402
from run_baseline import (  # noqa: E402
    assert_regular_grid,
    drop_observed_columns,
    iter_segments,
    last_valid_value,
)

# 30min 公共评估网格下的 4 个非重叠时间段（左开右闭步索引，每步 30 分钟）
SEGMENTS_30M = [
    ("0_1h", 0, 2),
    ("1_6h", 2, 12),
    ("6_24h", 12, 48),
    ("24_48h", 48, 96),
]

# 累计评估桶（与全项目 1h/6h/1d/2d 100% 一致）
CUM_BUCKETS_30M = [
    ("1h", 2),
    ("6h", 12),
    ("1d", 48),
    ("2d", 96),
]


def classify_regime(context: pd.DataFrame, target: str, freq: pd.Timedelta) -> dict:
    """严格因果地根据输入上下文末端状态判定工况，绝不使用任何未来信息。"""
    steps_2h = max(1, int(pd.Timedelta(hours=2) // freq))
    steps_6h = max(2, int(pd.Timedelta(hours=6) // freq))
    tail_2h = context.tail(steps_2h)
    tail_6h = context.tail(steps_6h)

    fan_on = float(tail_2h["风机运行"].mean()) if "风机运行" in tail_2h.columns and tail_2h["风机运行"].notna().any() else 1.0
    fan_hz = float(tail_2h["风频(Hz)"].mean()) if "风频(Hz)" in tail_2h.columns and tail_2h["风频(Hz)"].notna().any() else 50.0
    t_vals = tail_6h[target].dropna()
    ctx_std_6h = float(t_vals.std(ddof=0)) if len(t_vals) >= 2 else 0.0

    is_idle = (fan_on < 0.5) or (fan_hz < 5.0)
    regime_2 = "idle" if is_idle else "active"
    if is_idle:
        regime_3 = "idle"
    elif ctx_std_6h >= 5.0:
        regime_3 = "active_trans"
    else:
        regime_3 = "active_steady"

    return {
        "regime_2": regime_2,
        "regime_3": regime_3,
        "fan_on_2h": fan_on,
        "fan_hz_2h": fan_hz,
        "ctx_std_6h": ctx_std_6h,
    }


def align_to_30m_grid(
    pred_df: pd.DataFrame,
    future_df: pd.DataFrame,
    target: str,
    expected_len: int = 96,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将任意原生分辨率预测与真值严格按右闭右标聚合到 30min 公共网格，返回 (y_true, y_pred, valid_mask)。"""
    obs_col = observed_col_name(target)
    cols = ["timestamp", target] + ([obs_col] if obs_col in future_df.columns else [])
    actual = future_df[cols].copy().sort_values("timestamp").reset_index(drop=True)
    actual = actual.rename(columns={target: "y"})
    aligned = actual.merge(pred_df[["timestamp", "yhat"]], on="timestamp", how="left")
    if obs_col in aligned.columns:
        aligned["observed"] = aligned[obs_col].astype(bool)
    else:
        aligned["observed"] = aligned["y"].notna()

    aligned["y_obs"] = aligned["y"].where(aligned["observed"], np.nan)
    agg = aligned.set_index("timestamp")[["y_obs", "yhat"]].resample("30min", closed="right", label="right").mean()
    y_true = agg["y_obs"].to_numpy(dtype=np.float64)[:expected_len]
    y_pred = agg["yhat"].to_numpy(dtype=np.float64)[:expected_len]
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    return y_true, y_pred, valid


def fit_segment_weights(
    samples: list[dict],
    regime_key: str | None = None,
    grid_step: float = 0.02,
) -> dict[str, dict[str, float]]:
    """按工况与非重叠时间段网格搜索最小化 MAE 的最优收缩权重 w in [0, 1]。"""
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, grid_step), 4)
    if regime_key is None:
        groups = {"global": samples}
    else:
        groups: dict[str, list[dict]] = {}
        for s in samples:
            groups.setdefault(s[regime_key], []).append(s)

    weights: dict[str, dict[str, float]] = {}
    for gname, gsamples in sorted(groups.items()):
        weights[gname] = {}
        for seg_name, a, b in SEGMENTS_30M:
            errs_model = []
            errs_base = []
            y_list = []
            p_list = []
            b_list = []
            for s in gsamples:
                m = s["valid"][a:b]
                if not m.any():
                    continue
                y_list.append(s["y_true"][a:b][m])
                p_list.append(s["y_pred"][a:b][m])
                b_list.append(np.full(int(m.sum()), s["baseline"], dtype=np.float64))
            if not y_list:
                weights[gname][seg_name] = 0.0
                continue
            y_all = np.concatenate(y_list)
            p_all = np.concatenate(p_list)
            b_all = np.concatenate(b_list)
            # 向量化网格搜索最优 w
            best_w = 0.0
            best_mae = float(np.mean(np.abs(y_all - b_all)))
            for w in grid:
                pred_w = w * p_all + (1.0 - w) * b_all
                mae = float(np.mean(np.abs(y_all - pred_w)))
                if mae < best_mae - 1e-12:
                    best_mae = mae
                    best_w = float(w)
            weights[gname][seg_name] = best_w
    return weights


def apply_weights_to_sample(sample: dict, weights: dict[str, dict[str, float]], regime_key: str | None) -> np.ndarray:
    """将拟合好的分段权重应用于单个样本，生成融合后的 96 步 30min 预测。"""
    gname = "global" if regime_key is None else sample[regime_key]
    w_map = weights.get(gname) or weights.get("global")
    out = sample["y_pred"].copy()
    p0 = float(sample["baseline"])
    for seg_name, a, b in SEGMENTS_30M:
        w = float(w_map[seg_name]) if w_map else 1.0
        out[a:b] = w * out[a:b] + (1.0 - w) * p0
    return out


def evaluate_policy(
    samples: list[dict],
    weights: dict[str, dict[str, float]] | None,
    regime_key: str | None,
) -> dict:
    """按累计 1h/6h/1d/2d 桶汇总 MAE、RMSE、Persistence MAE、Skill、胜率与中位数。"""
    report = {}
    for bname, end_idx in CUM_BUCKETS_30M:
        n_tot = 0
        ae_sum = 0.0
        base_ae_sum = 0.0
        se_sum = 0.0
        base_se_sum = 0.0
        skills = []
        wins = 0
        for s in samples:
            m = s["valid"][:end_idx]
            if not m.any():
                continue
            y = s["y_true"][:end_idx][m]
            yhat_full = s["y_pred"] if weights is None else apply_weights_to_sample(s, weights, regime_key)
            yhat = yhat_full[:end_idx][m]
            base = np.full_like(y, s["baseline"], dtype=np.float64)

            err = yhat - y
            berr = base - y
            n = len(y)
            n_tot += n
            ae_sum += float(np.abs(err).sum())
            base_ae_sum += float(np.abs(berr).sum())
            se_sum += float((err ** 2).sum())
            base_se_sum += float((berr ** 2).sum())

            o_mae = float(np.abs(err).mean())
            o_bmae = float(np.abs(berr).mean())
            if o_bmae > 0:
                sk = 1.0 - o_mae / o_bmae
                skills.append(sk)
                if sk > 0:
                    wins += 1
        mae = ae_sum / max(n_tot, 1)
        bmae = base_ae_sum / max(n_tot, 1)
        rmse = math.sqrt(se_sum / max(n_tot, 1))
        brmse = math.sqrt(base_se_sum / max(n_tot, 1))
        report[bname] = {
            "n_origins": len(skills),
            "n_points": n_tot,
            "mae": mae,
            "persistence_mae": bmae,
            "mae_skill": 1.0 - mae / bmae if bmae > 0 else None,
            "rmse": rmse,
            "rmse_skill": 1.0 - rmse / brmse if brmse > 0 else None,
            "median_skill": statistics.median(skills) if skills else None,
            "wins": wins,
        }
    return report


def loho_cv_evaluate(samples: list[dict], regime_key: str | None) -> dict:
    """在训练机验证集上按机台留一交叉验证（LOHO-CV），评估融合策略对未见机台的真实泛化收益。"""
    hosts = sorted({s["host"] for s in samples})
    oof_samples = []
    for held_out in hosts:
        tr = [s for s in samples if s["host"] != held_out]
        va = [s for s in samples if s["host"] == held_out]
        if not tr or not va:
            continue
        w = fit_segment_weights(tr, regime_key=regime_key)
        for s in va:
            pred_oof = apply_weights_to_sample(s, w, regime_key)
            s_copy = dict(s)
            s_copy["y_pred"] = pred_oof
            oof_samples.append(s_copy)
    return evaluate_policy(oof_samples, weights=None, regime_key=None)


def collect_predictions(
    pipeline,
    files: list[Path],
    target: str,
    segment_id: str | None,
    start_after: str | None,
    context_points: int,
    horizon_points: int,
    stride_points: int,
    num_origins: int,
    batch_size: int,
) -> list[dict]:
    """用 Chronos-2 对给定文件列表执行严格因果滚动推理，返回逐样本 30min 对齐轨迹与工况信息。"""
    start_after_ts = None
    if start_after:
        start_after_ts = pd.Timestamp(start_after)
        if start_after_ts.tzinfo is not None:
            start_after_ts = start_after_ts.tz_convert("UTC").tz_localize(None)

    collected: list[dict] = []
    for path in files:
        frame = pd.read_parquet(path)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_localize(None)
        host = str(frame["item_id"].iloc[0])
        segments = iter_segments(frame)
        if segment_id is not None:
            segments = [(sid, sdf) for sid, sdf in segments if sid == segment_id]
        for sid, seg_df in segments:
            freq = assert_regular_grid(seg_df["timestamp"])
            latest = seg_df["timestamp"].max() - freq * horizon_points
            origins = [latest - freq * stride_points * i for i in range(num_origins)][::-1]
            for origin in origins:
                context = seg_df[seg_df["timestamp"] <= origin].tail(context_points).copy()
                if len(context) < context_points:
                    continue
                if start_after_ts is not None and context["timestamp"].iloc[0] < start_after_ts:
                    continue
                future = seg_df[seg_df["timestamp"] > origin].head(horizon_points).copy()
                if len(future) < horizon_points:
                    continue
                baseline = last_valid_value(context, target)
                if baseline is None:
                    continue
                regime = classify_regime(context, target, freq)
                model_ctx = drop_observed_columns(context)
                pred_raw = pipeline.predict_df(
                    model_ctx,
                    prediction_length=len(future),
                    quantile_levels=[0.1, 0.5, 0.9],
                    id_column="item_id",
                    timestamp_column="timestamp",
                    target=[target],
                    batch_size=batch_size,
                )
                pred_raw["timestamp"] = pd.to_datetime(pred_raw["timestamp"], utc=True).dt.tz_localize(None)
                pred_t = pred_raw[pred_raw["target_name"] == target][["timestamp", "predictions"]].rename(
                    columns={"predictions": "yhat"}
                )
                y_true, y_pred, valid = align_to_30m_grid(pred_t, future, target, expected_len=96)
                if not valid.any():
                    continue
                collected.append(
                    {
                        "host": host,
                        "segment_id": sid,
                        "origin": origin.isoformat(),
                        "baseline": float(baseline),
                        "y_true": y_true,
                        "y_pred": y_pred,
                        "valid": valid,
                        **regime,
                    }
                )
        print(f"  collected {path.name}: cumulative samples={len(collected)}", flush=True)
    return collected


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Chronos-2 微调模型路径")
    p.add_argument("--val-files", nargs="+", type=Path, required=True, help="用于拟合门控/收缩权重的训练机文件")
    p.add_argument("--test-files", nargs="+", type=Path, required=True, help="严格隔离外部盲测机台文件")
    p.add_argument("--target", default="洁净室压力(mBar)")
    p.add_argument("--segment-id", default="2026-11_12")
    p.add_argument("--val-start-after", required=True, help="训练机验证段起点（严格无训练泄漏）")
    p.add_argument("--test-start-after", required=True, help="隔离测试机盲测起点")
    p.add_argument("--context-points", type=int, required=True)
    p.add_argument("--horizon-points", type=int, required=True)
    p.add_argument("--stride-points", type=int, required=True)
    p.add_argument("--val-num-origins", type=int, default=30)
    p.add_argument("--test-num-origins", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--local-files-only",
        action="store_true",
        help="仅使用本地缓存权重，不访问 HuggingFace Hub（默认 False）",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    from chronos import Chronos2Pipeline

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = Chronos2Pipeline.from_pretrained(
        args.model, device_map=args.device, local_files_only=args.local_files_only
    )

    print("=== [1/4] Collecting validation predictions on training hosts (strict time holdout) ===", flush=True)
    val_samples = collect_predictions(
        pipeline=pipeline,
        files=args.val_files,
        target=args.target,
        segment_id=args.segment_id,
        start_after=args.val_start_after,
        context_points=args.context_points,
        horizon_points=args.horizon_points,
        stride_points=args.stride_points,
        num_origins=args.val_num_origins,
        batch_size=args.batch_size,
    )
    print(f"Total val samples={len(val_samples)}", flush=True)

    print("=== [2/4] Fitting S1(global) / S2(2-regime) / S3(3-regime) & running LOHO-CV on val hosts ===", flush=True)
    val_raw = evaluate_policy(val_samples, weights=None, regime_key=None)
    val_by_r2 = {
        r: evaluate_policy([s for s in val_samples if s["regime_2"] == r], None, None)
        for r in ["idle", "active"]
    }
    val_by_r3 = {
        r: evaluate_policy([s for s in val_samples if s["regime_3"] == r], None, None)
        for r in ["idle", "active_steady", "active_trans"]
    }

    strategies = {
        "S1_global": None,
        "S2_regime2": "regime_2",
        "S3_regime3": "regime_3",
    }
    fitted_weights = {}
    loho_results = {}
    for sname, rkey in strategies.items():
        fitted_weights[sname] = fit_segment_weights(val_samples, regime_key=rkey)
        loho_results[sname] = loho_cv_evaluate(val_samples, regime_key=rkey)
        print(
            f"  [LOHO-CV] {sname:<11}: 1h={loho_results[sname]['1h']['mae_skill']*100:+6.2f}% | "
            f"6h={loho_results[sname]['6h']['mae_skill']*100:+6.2f}% | "
            f"1d={loho_results[sname]['1d']['mae_skill']*100:+6.2f}% | "
            f"2d={loho_results[sname]['2d']['mae_skill']*100:+6.2f}%",
            flush=True,
        )

    # 严格按训练机 LOHO-CV 的 2d MAE 选出唯一主策略（绝不偷看测试机！）
    selected_strategy = min(loho_results.keys(), key=lambda k: loho_results[k]["2d"]["mae"])
    print(f"  -> Selected PRIMARY policy by val LOHO-CV 2d MAE: {selected_strategy}", flush=True)

    print("=== [3/4] Collecting blind test predictions on 5 isolated hosts ===", flush=True)
    test_samples = collect_predictions(
        pipeline=pipeline,
        files=args.test_files,
        target=args.target,
        segment_id=args.segment_id,
        start_after=args.test_start_after,
        context_points=args.context_points,
        horizon_points=args.horizon_points,
        stride_points=args.stride_points,
        num_origins=args.test_num_origins,
        batch_size=args.batch_size,
    )
    print(f"Total blind test samples={len(test_samples)}", flush=True)

    print("=== [4/4] Evaluating raw vs S1 / S2 / S3 on 5 isolated hosts ===", flush=True)
    test_raw = evaluate_policy(test_samples, weights=None, regime_key=None)
    test_results = {"raw": test_raw}
    for sname, rkey in strategies.items():
        test_results[sname] = evaluate_policy(test_samples, fitted_weights[sname], rkey)

    # 分机台与分工况拆解（raw vs selected_strategy）
    sel_rkey = strategies[selected_strategy]
    sel_w = fitted_weights[selected_strategy]
    by_host = {}
    for h in sorted({s["host"] for s in test_samples}):
        hs = [s for s in test_samples if s["host"] == h]
        by_host[h] = {
            "raw": evaluate_policy(hs, None, None),
            "selected": evaluate_policy(hs, sel_w, sel_rkey),
            "S1_global": evaluate_policy(hs, fitted_weights["S1_global"], None),
            "S2_regime2": evaluate_policy(hs, fitted_weights["S2_regime2"], "regime_2"),
            "S3_regime3": evaluate_policy(hs, fitted_weights["S3_regime3"], "regime_3"),
            "regime_counts": {
                r: sum(1 for s in hs if s["regime_3"] == r)
                for r in ["idle", "active_steady", "active_trans"]
            },
        }
    test_by_r3 = {
        r: {
            "raw": evaluate_policy([s for s in test_samples if s["regime_3"] == r], None, None),
            "selected": evaluate_policy([s for s in test_samples if s["regime_3"] == r], sel_w, sel_rkey),
        }
        for r in ["idle", "active_steady", "active_trans"]
    }

    # 保存可直接用于生产部署的策略文件
    policy = {
        "model": args.model,
        "target": args.target,
        "context_points": args.context_points,
        "horizon_points": args.horizon_points,
        "selected_strategy": selected_strategy,
        "selected_regime_key": sel_rkey,
        "selected_weights": sel_w,
        "all_fitted_weights": fitted_weights,
    }
    (args.output_dir / "blend_policy.json").write_text(
        json.dumps(policy, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = {
        "policy": policy,
        "val_summary": {
            "n_samples": len(val_samples),
            "raw": val_raw,
            "by_regime2_raw": val_by_r2,
            "by_regime3_raw": val_by_r3,
            "loho_cv": loho_results,
        },
        "test_summary": {
            "n_samples": len(test_samples),
            "overall": test_results,
            "by_host": by_host,
            "by_regime3": test_by_r3,
        },
    }
    out_report = args.output_dir / "regime_blend_report.json"
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE report={out_report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
