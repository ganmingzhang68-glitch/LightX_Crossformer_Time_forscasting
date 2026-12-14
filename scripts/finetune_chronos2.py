#!/usr/bin/env python3
"""Chronos-2 红/蓝契约微调脚本（LoRA / Full）。

修复要点（对应 2026-12-12 审查报告 C-02 / M-02）：
1. 强制隔离测试设备 04-X450-4，默认禁止进入 --train-files / --val-files。
2. 送入 Chronos-2 前显式剔除 `*__observed` 掩码列，避免掩码混入协变量。
3. 验证集构造多滚动起点子序列（build_validation_series），解决每台设备仅评估 1 个窗口的问题。
4. 开启 load_best_model_at_end=True，按最低 eval_loss 回滚最佳权重，避免保存过拟合的末步权重。
5. 修正文件头示例命令（不再误用 04-X450-4 作为验证集）。

示例（17 台机台 5min 全厂统一模型训练，时间留出最后 10 天作验证）：
  python scripts/finetune_chronos2.py \
    --train-files data/*_fleet_17f_5min.parquet \
    --val-days 10 --val-stride 144 \
    --targets "洁净室压力(mBar)" \
    --finetune-mode lora --num-steps 1200 --batch-size 16 --grad-accum 2 \
    --context-length 288 --prediction-length 72 \
    --output-dir outputs/Model_U_5min_6h
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from features import COVARIATES, INPUT_FEATURES, ISOLATED_TEST_HOSTS, OUTPUT_FEATURES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-files", nargs="+", required=True)
    parser.add_argument(
        "--val-files",
        nargs="+",
        default=None,
        help="显式验证文件；默认与 --val-days 二选一",
    )
    parser.add_argument(
        "--val-days",
        type=int,
        default=0,
        help="每台训练设备留出最后 N 天作为时间验证集",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=list(OUTPUT_FEATURES),
        help="预测目标列名（单目标拆分可传 --targets '洁净室压力(mBar)'，其余输入自动作为协变量保留）",
    )
    parser.add_argument(
        "--val-stride",
        type=int,
        default=144,
        help="构造多起点验证窗口的步长（默认 144 = 1 天）；0 表示不做滚动展开",
    )
    parser.add_argument("--prediction-length", type=int, default=1008)
    parser.add_argument(
        "--context-length",
        type=int,
        default=144,
        help="10 分钟分辨率下 1 天 = 144；7 天 = 1008",
    )
    parser.add_argument("--min-past", type=int, default=None, help="default: context_length")
    parser.add_argument("--finetune-mode", choices=["full", "lora"], default="lora")
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="default: 5e-6 for lora, 1e-6 for full",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--model", default="amazon/chronos-2")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="仅使用本地缓存权重，不访问 HuggingFace Hub（默认 False，首次运行可自动下载）",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--allow-device-04",
        action="store_true",
        help="显式允许设备 04 进入训练/验证（默认禁止以维护外部测试隔离）",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def assert_no_isolated_hosts(frame: pd.DataFrame, split_name: str, allow_device_04: bool = False) -> None:
    """防止隔离测试设备误入训练或验证集。"""
    if allow_device_04:
        return
    hosts = set(frame["item_id"].astype(str).unique())
    leaked = sorted(hosts.intersection(ISOLATED_TEST_HOSTS))
    if leaked:
        raise ValueError(
            f"isolated test host(s) {leaked} found in {split_name} split; "
            "pass --allow-device-04 only if intentionally changing evaluation protocol"
        )


def load_prepared(
    files: list[str],
    split_name: str = "data",
    allow_device_04: bool = False,
    targets: list[str] | None = None,
) -> pd.DataFrame:
    """读取预处理宽表并动态保留目标与全部可用协变量（显式剔除 `*__observed` 掩码列）。"""
    target_cols = list(targets) if targets is not None else list(OUTPUT_FEATURES)
    frames = [pd.read_parquet(path) for path in files]
    frame = pd.concat(frames, ignore_index=True)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_localize(None)
    frame = frame.sort_values(["item_id", "timestamp"]).reset_index(drop=True)
    missing = sorted(set(target_cols) - set(frame.columns))
    if missing:
        raise ValueError(f"prepared data is missing target columns: {missing}")
    frame = frame.drop_duplicates(["item_id", "timestamp"], keep="last").reset_index(drop=True)
    assert_no_isolated_hosts(frame, split_name=split_name, allow_device_04=allow_device_04)

    # 校验每台设备（及每段 segment_id）时间网格严格等间隔。
    has_segment = "segment_id" in frame.columns
    group_cols = ["item_id", "segment_id"] if has_segment else ["item_id"]
    for key, grp in frame.groupby(group_cols, sort=False):
        grp = grp.sort_values("timestamp")
        if len(grp) >= 2:
            diffs = grp["timestamp"].diff().dropna()
            freq = diffs.iloc[0]
            if freq <= pd.Timedelta(0) or not (diffs == freq).all():
                raise ValueError(f"irregular timestamp grid in {split_name} for {key}")

    # 自动识别数据中的业务协变量：保留除元数据、目标与 `*__observed` 外的所有列（自动兼容 12 特征与 17 特征及单目标拆分）。
    excluded = {"item_id", "segment_id", "timestamp"} | set(target_cols)
    model_covs = [
        c for c in frame.columns if c not in excluded and not c.endswith("__observed")
    ]
    if not model_covs:
        raise ValueError(f"no covariate columns found in {split_name}")
    meta_cols = ["item_id", "segment_id", "timestamp"] if has_segment else ["item_id", "timestamp"]
    return frame[meta_cols + target_cols + model_covs].copy()


def to_chronos_series_frame(df: pd.DataFrame) -> pd.DataFrame:
    """将多段数据按 (item_id, segment_id) 合并为独立序列 ID，确保 Chronos-2 绝不跨段滑窗。"""
    out = df.copy()
    if "segment_id" in out.columns:
        out["item_id"] = out["item_id"].astype(str) + "__" + out["segment_id"].astype(str)
        out = out.drop(columns=["segment_id"])
    return out.sort_values(["item_id", "timestamp"]).reset_index(drop=True)


def split_train_val_time(df: pd.DataFrame, val_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按每台设备独立切分最后 val_days 天作为验证集，保证训练与验证严格不重叠。"""
    if val_days <= 0:
        raise ValueError("val_days must be > 0 for time split")
    cutoff = df.groupby("item_id")["timestamp"].transform("max") - pd.Timedelta(days=val_days)
    val_df = df[df["timestamp"] >= cutoff].copy().reset_index(drop=True)
    train_df = df[df["timestamp"] < cutoff].copy().reset_index(drop=True)
    if val_df.empty or train_df.empty:
        raise ValueError("empty train or validation split after time split")
    return train_df, val_df


def build_validation_series(
    val_df: pd.DataFrame,
    context_length: int,
    prediction_length: int,
    val_stride: int,
) -> pd.DataFrame:
    """将验证集按滚动窗口展开为多条独立验证序列，避免每台设备只评估单个尾部窗口。"""
    if val_stride <= 0:
        return val_df.copy()
    window_len = context_length + prediction_length
    slices = []
    for host, grp in val_df.groupby("item_id", sort=True):
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        n = len(grp)
        if n < window_len:
            continue
        # 从最晚完整窗口倒推取样，确保覆盖验证段尾端并按时间正序排列。
        starts = list(range(n - window_len, -1, -val_stride))[::-1]
        for idx, start in enumerate(starts):
            sub = grp.iloc[start : start + window_len].copy()
            sub["item_id"] = f"{host}__val{idx:03d}"
            slices.append(sub)
    if not slices:
        return val_df.copy()
    return pd.concat(slices, ignore_index=True)


def main() -> int:
    args = parse_args()
    from chronos import Chronos2Pipeline
    from chronos.chronos2.preprocess import from_data_frame

    if args.val_files and args.val_days > 0:
        raise SystemExit("use either --val-files or --val-days, not both")

    targets = list(args.targets)
    train_df = load_prepared(
        args.train_files, split_name="train", allow_device_04=args.allow_device_04, targets=targets
    )
    val_df = None
    val_mode = "none"
    if args.val_files:
        val_mode = "device"
        val_df = load_prepared(
            args.val_files, split_name="val", allow_device_04=args.allow_device_04, targets=targets
        )
    elif args.val_days > 0:
        val_mode = "time"
        train_df, val_df = split_train_val_time(train_df, args.val_days)

    raw_train_hosts = sorted(train_df["item_id"].astype(str).unique().tolist())
    raw_val_hosts = sorted(val_df["item_id"].astype(str).unique().tolist()) if val_df is not None else []
    actual_covs = [c for c in train_df.columns if c not in {"item_id", "segment_id", "timestamp"} | set(targets)]

    train_series_df = to_chronos_series_frame(train_df)
    val_expanded_df = None
    if val_df is not None:
        val_series_df = to_chronos_series_frame(val_df)
        val_expanded_df = build_validation_series(
            val_series_df,
            context_length=args.context_length,
            prediction_length=args.prediction_length,
            val_stride=args.val_stride,
        )

    print(
        f"train rows={len(train_series_df)} series={train_series_df['item_id'].nunique()} "
        f"(hosts={raw_train_hosts}, targets={targets}, n_covs={len(actual_covs)}) "
        f"range={train_series_df['timestamp'].min()} .. {train_series_df['timestamp'].max()}"
    )
    if val_expanded_df is not None:
        print(
            f"val   rows={len(val_expanded_df)} windows={val_expanded_df['item_id'].nunique()} "
            f"(raw_hosts={raw_val_hosts}, val_mode={val_mode}) "
            f"range={val_df['timestamp'].min()} .. {val_df['timestamp'].max()}"
        )

    train_inputs = from_data_frame(
        train_series_df,
        target_columns=targets,
        prediction_length=args.prediction_length,
        id_column="item_id",
        timestamp_column="timestamp",
    )
    val_inputs = None
    if val_expanded_df is not None:
        val_inputs = from_data_frame(
            val_expanded_df,
            target_columns=targets,
            prediction_length=args.prediction_length,
            id_column="item_id",
            timestamp_column="timestamp",
        )
    for name, inputs in [("train", train_inputs), ("val", val_inputs)]:
        if inputs is None:
            continue
        print(f"{name}: {len(inputs)} series; first shape={tuple(inputs[0]['context'].shape)} "
              f"n_targets={inputs[0]['n_targets']} n_covariates={inputs[0]['n_covariates']}")

    if args.dry_run:
        print("DRY_RUN_OK: inputs validated; training not started")
        return 0

    if args.device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but not available")
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        free_gb = free_bytes / 1024**3
        total_gb = total_bytes / 1024**3
        print(f"GPU free={free_gb:.1f}GB / total={total_gb:.1f}GB")
        required = 10.0 if args.finetune_mode == "full" else 7.0
        if free_gb < required:
            print(
                f"WARNING: only {free_gb:.1f}GB free; {args.finetune_mode} needs about {required:.0f}GB. "
                "Free the GPU or use a smaller batch / chronos-2-small before training."
            )

    learning_rate = args.learning_rate
    if learning_rate is None:
        learning_rate = 5e-6 if args.finetune_mode == "lora" else 1e-6
    min_past = args.min_past if args.min_past is not None else args.context_length

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "args": vars(args),
        "val_mode": val_mode,
        "train_hosts": raw_train_hosts,
        "val_hosts": raw_val_hosts,
        "input_features": targets + actual_covs,
        "targets": targets,
        "covariates": actual_covs,
        "train_rows": len(train_series_df),
        "train_items": int(train_series_df["item_id"].nunique()),
        "val_rows": len(val_df) if val_df is not None else 0,
        "val_windows": int(val_expanded_df["item_id"].nunique()) if val_expanded_df is not None else 0,
    }
    (output_dir / "train_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    pipeline = Chronos2Pipeline.from_pretrained(
        args.model, device_map=args.device, local_files_only=args.local_files_only
    )
    lora_config = None
    if args.finetune_mode == "lora":
        lora_config = {
            "r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "target_modules": [
                "self_attention.q",
                "self_attention.v",
                "self_attention.k",
                "self_attention.o",
                "output_patch_embedding.output_layer",
            ],
        }

    extra_trainer_kwargs = {
        "logging_steps": args.logging_steps,
        "gradient_accumulation_steps": args.grad_accum,
        "gradient_checkpointing": args.gradient_checkpointing,
        "seed": args.seed,
        "report_to": "none",
    }
    if val_inputs is not None:
        # 显式按最低 eval_loss 自动回滚最佳权重，避免保存过拟合末步权重。
        extra_trainer_kwargs.update(
            {
                "eval_steps": args.eval_steps,
                "save_steps": args.eval_steps,
                "load_best_model_at_end": True,
                "metric_for_best_model": "eval_loss",
                "greater_is_better": False,
                "save_total_limit": 3,
            }
        )

    pipeline.fit(
        inputs=train_inputs,
        validation_inputs=val_inputs,
        prediction_length=args.prediction_length,
        context_length=args.context_length,
        min_past=min_past,
        finetune_mode=args.finetune_mode,
        lora_config=lora_config,
        learning_rate=learning_rate,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        output_dir=output_dir,
        **extra_trainer_kwargs,
    )
    save_dir = output_dir / "finetuned-ckpt"
    print(f"TRAIN_COMPLETE saved={save_dir} (load_best_model_at_end={val_inputs is not None})")

    inference_config = {
        "model": str(save_dir),
        "input_features": targets + actual_covs,
        "targets": targets,
        "covariates": actual_covs,
        "context_length": args.context_length,
        "prediction_length": args.prediction_length,
    }
    (output_dir / "inference_config.json").write_text(
        json.dumps(inference_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
