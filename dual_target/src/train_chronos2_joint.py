#!/usr/bin/env python3
"""打印态 12f 双目标联合预测 Chronos-2（同时输出 H13压差 与 洁净室压力）。

说明：
- 复用 chronos-forecasting 3.0.0 原生多目标接口：
  from_data_frame(..., target_columns=OUTPUT_FEATURES)
  predict_df(..., target=OUTPUT_FEATURES, quantile_levels=[0.1, 0.5, 0.9])
- 内部按通道独立归一化，天然避免 H13 与洁净室压力的量级失衡。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from eval_metrics import load_origin_arrays, save_eval_bundle  # noqa: E402
from features_12 import (  # noqa: E402
    FEATURE_SETS,
    ISOLATED_TEST_HOSTS,
    OUTPUT_FEATURES,
    TRAIN_SCOPES,
    VAL_CUTOFF_UTC,
    observed_col_name,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

TARGET_TAGS = {
    "H13压差(mBar)": "h13",
    "洁净室压力(mBar)": "cr",
}


def load_train_val_series_joint(
    data_dir: Path,
    train_hosts: list[str],
    feature_cols: list[str],
    cutoff_ts: pd.Timestamp,
    context_length: int,
    prediction_length: int,
    val_origins: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    min_len = context_length + prediction_length
    tr_parts = []
    cache: dict[tuple[str, str], pd.DataFrame] = {}

    for h in train_hosts:
        df = pd.read_parquet(data_dir / f"{h}_printing_12f_10min.parquet")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        for seg_id, grp in df.groupby("segment_id", sort=False):
            grp = grp.sort_values("timestamp").reset_index(drop=True)
            cache[(h, str(seg_id))] = grp
            sub = grp[grp["timestamp"] <= cutoff_ts].copy()
            if len(sub) < min_len:
                continue
            sub["item_id"] = f"{h}__{seg_id}"
            tr_parts.append(sub[["item_id", "timestamp"] + feature_cols])

    if not tr_parts:
        raise ValueError("无满足最小长度的训练打印段")
    train_df = pd.concat(tr_parts, ignore_index=True)

    va_parts = []
    for idx, o in enumerate(val_origins):
        if o["host"] not in train_hosts:
            continue
        grp = cache[(o["host"], o["segment_id"])]
        st = int(o["start_idx"])
        sub = grp.iloc[st : st + context_length + prediction_length].copy()
        sub["item_id"] = f"val_{idx:04d}_{o['host']}"
        va_parts.append(sub[["item_id", "timestamp"] + feature_cols])
    val_df = pd.concat(va_parts, ignore_index=True) if va_parts else None
    return train_df, val_df


def predict_on_origins_joint(
    pipeline,
    data_dir: Path,
    origins: list[dict],
    feature_cols: list[str],
    targets: list[str],
    context_length: int,
    prediction_length: int,
    batch_size: int = 32,
) -> dict[str, dict[str, np.ndarray]]:
    # 先加载全量上下文（含两个目标的原始观测掩码，用于分别准确提取 p0 与 y_true）
    target_truths = {}
    for t in targets:
        _, yt, vm, p0 = load_origin_arrays(data_dir, origins, t, feature_cols)
        target_truths[t] = {"y_true": yt, "valid": vm, "p0": p0}

    # 构建仅含业务特征列的输入上下文（严禁混入 __observed 掩码）
    cache: dict[tuple[str, str], pd.DataFrame] = {}
    for h in sorted(set(o["host"] for o in origins)):
        df = pd.read_parquet(data_dir / f"{h}_printing_12f_10min.parquet")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        for seg_id, grp in df.groupby("segment_id", sort=False):
            cache[(h, str(seg_id))] = grp.sort_values("timestamp").reset_index(drop=True)

    ctx_parts = []
    uid_order = []
    for i, o in enumerate(origins):
        uid = f"eval_{i:05d}"
        uid_order.append(uid)
        grp = cache[(o["host"], o["segment_id"])]
        st = int(o["start_idx"])
        c = grp.iloc[st : st + context_length][["timestamp"] + feature_cols].copy()
        c.insert(0, "item_id", uid)
        ctx_parts.append(c)
    full_ctx = pd.concat(ctx_parts, ignore_index=True)

    pred_df = pipeline.predict_df(
        full_ctx,
        id_column="item_id",
        timestamp_column="timestamp",
        target=targets,
        prediction_length=prediction_length,
        quantile_levels=[0.1, 0.5, 0.9],
        batch_size=batch_size,
        context_length=context_length,
    )
    cols = {str(c): c for c in pred_df.columns}
    id_col = "item_id" if "item_id" in pred_df.columns else "id"
    if "target_name" not in pred_df.columns:
        raise ValueError(f"多目标 predict_df 缺少 target_name 列，实际列: {list(pred_df.columns)}")
    q10_col = cols.get("0.1", "predictions")
    q50_col = cols.get("0.5", "predictions")
    q90_col = cols.get("0.9", "predictions")

    pred_df = pred_df.sort_values([id_col, "target_name", "timestamp"])
    n = len(origins)
    for t in targets:
        sub = pred_df[pred_df["target_name"].astype(str) == t]
        by_id = {str(k): g for k, g in sub.groupby(id_col, sort=False)}
        yq10 = np.full((n, prediction_length), np.nan, dtype=np.float32)
        yq50 = np.full((n, prediction_length), np.nan, dtype=np.float32)
        yq90 = np.full((n, prediction_length), np.nan, dtype=np.float32)
        for i, uid in enumerate(uid_order):
            g = by_id[uid]
            expected = pd.date_range(pd.Timestamp(origins[i]["origin_ts"]) + pd.Timedelta(minutes=10),
                                     periods=prediction_length, freq="10min")
            if not pd.DatetimeIndex(g["timestamp"]).equals(expected):
                raise ValueError(f"Forecast timestamps mismatch: {uid}, {t}")
            yq10[i] = g[q10_col].to_numpy(dtype=np.float32)[:prediction_length]
            yq50[i] = g[q50_col].to_numpy(dtype=np.float32)[:prediction_length]
            yq90[i] = g[q90_col].to_numpy(dtype=np.float32)[:prediction_length]
        target_truths[t]["q10"] = yq10
        target_truths[t]["q50"] = yq50
        target_truths[t]["q90"] = yq90
    return target_truths


def save_dual_c2(
    out_dir: Path,
    split_prefix: str,
    origins: list[dict],
    res_map: dict[str, dict[str, np.ndarray]],
    targets: list[str],
    meta: dict,
) -> dict:
    bkey = "48h" if int(origins[0]["pred_len"]) >= 288 else ("24h" if int(origins[0]["pred_len"]) >= 144 else "12h")
    summary = {"split": split_prefix, "bkey": bkey, "targets": {}}
    for t in targets:
        tag = TARGET_TAGS[t]
        r = res_map[t]
        rep = save_eval_bundle(
            out_dir,
            f"{split_prefix}_{tag}",
            origins,
            r["y_true"],
            r["q50"],
            r["valid"],
            r["p0"],
            t,
            extra_arrays={"q10": r["q10"], "q90": r["q90"]},
            meta=meta | {"target_tag": tag},
        )
        summary["targets"][tag] = {
            sl: {
                "mae": rep["slices"][sl]["buckets"][bkey]["mae"],
                "skill": rep["slices"][sl]["buckets"][bkey]["mae_skill"],
                "t_h": rep["slices"][sl]["divergence"]["tail_to_head_ratio"],
            }
            for sl in ("ALL", "X450_FAMILY", "X880")
            if sl in rep["slices"]
        }
    (out_dir / f"{split_prefix}_joint_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--mode", choices=["zero_shot", "lora"], required=True)
    p.add_argument("--feature-set", choices=list(FEATURE_SETS.keys()), default="12f")
    p.add_argument("--train-scope", choices=list(TRAIN_SCOPES.keys()), default="fleet")
    p.add_argument("--seq-len", type=int, default=72)
    p.add_argument("--pred-len", type=int, default=144)
    p.add_argument("--window-name", default="12h_to_24h")
    p.add_argument("--cutoff-utc", default=VAL_CUTOFF_UTC)
    p.add_argument("--num-steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=5e-6)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--eval-split", choices=["val", "test"], default="val")
    p.add_argument("--seed", type=int, default=20261225)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    import torch
    from chronos import Chronos2Pipeline
    from base_model import load_adapter, resolve_base

    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_cols = FEATURE_SETS[args.feature_set]
    targets = list(OUTPUT_FEATURES)
    train_hosts = TRAIN_SCOPES[args.train_scope]
    leaked = sorted(set(train_hosts).intersection(ISOLATED_TEST_HOSTS))
    if leaked:
        raise SystemExit(f"严禁隔离盲测机进入训练: {leaked}")

    device_map = "cuda" if torch.cuda.is_available() else "cpu"

    if args.mode == "zero_shot" or args.eval_only:
        ckpt_path = str(args.output_dir / "finetuned-ckpt") if (args.eval_only and args.mode == "lora") else "amazon/chronos-2"
        if args.mode == "lora":
            pipeline = load_adapter(ckpt_path, device_map)
        else:
            pipeline = Chronos2Pipeline.from_pretrained(str(resolve_base()), device_map=device_map, local_files_only=True)
        origins = json.loads((args.data_dir / f"eval_origins_{args.eval_split}.json").read_text(encoding="utf-8"))[args.window_name]
        t0 = time.time()
        res_map = predict_on_origins_joint(
            pipeline, args.data_dir, origins, feature_cols, targets,
            args.seq_len, args.pred_len, batch_size=args.eval_batch_size,
        )
        summary = save_dual_c2(
            args.output_dir, args.eval_split, origins, res_map, targets,
            {
                "model": f"Chronos2_joint_{args.mode}",
                "ckpt": ckpt_path,
                "train_scope": args.train_scope,
                "feature_set": args.feature_set,
                "window_name": args.window_name,
                "eval_elapsed_sec": round(time.time() - t0, 2),
            },
        )
        print(
            f"[C2-JOINT {args.mode} {args.eval_split}] "
            + json.dumps(summary["targets"], ensure_ascii=False),
            flush=True,
        )
        return 0

    from chronos.chronos2.preprocess import from_data_frame

    cutoff_ts = pd.Timestamp(args.cutoff_utc)
    val_origins = json.loads((args.data_dir / "eval_origins_val.json").read_text(encoding="utf-8"))[args.window_name]
    train_df, val_df = load_train_val_series_joint(
        args.data_dir, train_hosts, feature_cols, cutoff_ts,
        args.seq_len, args.pred_len, val_origins,
    )
    print(
        f"[C2-JOINT-LoRA] scope={args.train_scope} feat={args.feature_set} win={args.window_name} "
        f"train_series={train_df['item_id'].nunique()} rows={len(train_df)} "
        f"val_windows={val_df['item_id'].nunique() if val_df is not None else 0}",
        flush=True,
    )

    train_inputs = from_data_frame(
        train_df, target_columns=targets, prediction_length=args.pred_len,
        id_column="item_id", timestamp_column="timestamp",
    )
    val_inputs = from_data_frame(
        val_df, target_columns=targets, prediction_length=args.pred_len,
        id_column="item_id", timestamp_column="timestamp",
    ) if val_df is not None else None

    t0 = time.time()
    pipeline = Chronos2Pipeline.from_pretrained(str(resolve_base()), device_map=device_map, local_files_only=True)
    ft_pipeline = pipeline.fit(
        inputs=train_inputs,
        validation_inputs=val_inputs,
        prediction_length=args.pred_len,
        context_length=args.seq_len,
        finetune_mode="lora",
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        output_dir=str(args.output_dir),
        finetuned_ckpt_name="finetuned-ckpt",
        lora_config={"r": args.lora_r, "lora_alpha": args.lora_alpha},
        logging_steps=50,
        eval_steps=args.eval_steps,
        load_best_model_at_end=True if val_inputs is not None else False,
        gradient_accumulation_steps=args.grad_accum,
        seed=args.seed,
    )
    train_sec = round(time.time() - t0, 2)

    res_map = predict_on_origins_joint(
        ft_pipeline, args.data_dir, val_origins, feature_cols, targets,
        args.seq_len, args.pred_len, batch_size=args.eval_batch_size,
    )
    summary = save_dual_c2(
        args.output_dir, "val", val_origins, res_map, targets,
        {
            "model": "Chronos2_joint_lora",
            "train_scope": args.train_scope,
            "feature_set": args.feature_set,
            "window_name": args.window_name,
            "train_series": int(train_df["item_id"].nunique()),
            "num_steps": args.num_steps,
            "train_elapsed_sec": train_sec,
        },
    )
    print(
        f"[C2-JOINT-LoRA DONE] elapsed={train_sec}s | "
        + json.dumps(summary["targets"], ensure_ascii=False),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
