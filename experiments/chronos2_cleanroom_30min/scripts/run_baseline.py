#!/usr/bin/env python3
"""Chronos-2 零样本或微调模型滚动评估脚本。

修复要点（对应 2026-12-12 审查报告 H-02 / H-03 / M-02）：
1. 校验输入时间戳严格等间隔，避免静默跨缺口滑窗。
2. 送入 Chronos-2 推理前显式剔除 `*__observed` 掩码列，防止掩码被误作协变量。
3. persistence 严格取输入窗口内最后一个真实观测值（非 NaN 且 observed=True）；全缺则跳过该起点。
4. 先按真实时间步 `[:steps]` 截断未来窗口，再按观测掩码过滤有效点算指标，禁止先 `dropna` 再切片。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import observed_col_name

HORIZON_DURATIONS = {
    "1h": pd.Timedelta(hours=1),
    "6h": pd.Timedelta(hours=6),
    "1d": pd.Timedelta(days=1),
    "2d": pd.Timedelta(days=2),
    "3d": pd.Timedelta(days=3),
    "7d": pd.Timedelta(days=7),
}

HORIZON_BUCKETS = {
    "1h": 6,
    "6h": 36,
    "1d": 144,
    "2d": 288,
    "3d": 432,
    "7d": 1008,
}


def horizon_buckets_for_freq(freq: pd.Timedelta) -> dict[str, int]:
    """根据实际采样周期动态计算 1h/6h/1d/2d/3d/7d 对应的步数，兼容 5min/10min/30min。"""
    step_sec = int(freq.total_seconds())
    out = {}
    for name, delta in HORIZON_DURATIONS.items():
        dur_sec = int(delta.total_seconds())
        if dur_sec >= step_sec and dur_sec % step_sec == 0:
            out[name] = dur_sec // step_sec
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--context-points", type=int, default=144)
    parser.add_argument("--horizon-points", type=int, default=1008)
    parser.add_argument("--origin", default=None, help="ISO timestamp; default latest complete origin")
    parser.add_argument(
        "--stride-points",
        type=int,
        default=0,
        help="if >0, also evaluate origins every N points",
    )
    parser.add_argument("--num-origins", type=int, default=1)
    parser.add_argument("--segment-id", default=None, help="多段数据时可选指定单个 segment_id（如 2026-11）")
    parser.add_argument(
        "--start-after",
        default=None,
        help="ISO 时间戳；强制输入上下文窗口起点 >= start_after（用于无泄漏验证集评估）",
    )
    parser.add_argument(
        "--eval-grid-freq",
        default=None,
        help="可选统一评估网格频率（如 30min）；不同分辨率模型先聚合到同一评估网格再打分",
    )
    parser.add_argument("--model", default="amazon/chronos-2")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="仅使用本地缓存权重，不访问 HuggingFace Hub（默认 False）",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def assert_regular_grid(timestamps: pd.Series) -> pd.Timedelta:
    """校验时间序列严格递增且等间隔，返回采样间隔。"""
    if len(timestamps) < 2:
        raise ValueError("need at least 2 timestamps to verify regular grid")
    diffs = timestamps.diff().dropna()
    freq = diffs.iloc[0]
    if freq <= pd.Timedelta(0):
        raise ValueError(f"non-positive timestamp step detected: {freq}")
    if not (diffs == freq).all():
        bad = diffs[diffs != freq]
        raise ValueError(
            f"irregular timestamp grid detected: expected {freq}, found {bad.iloc[0]} "
            f"at row {bad.index[0]} ({len(bad)} irregular steps)"
        )
    return freq


def drop_observed_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """剔除 `*__observed` 评估掩码列及 `segment_id` 元数据列，避免 Chronos-2 误作协变量。"""
    keep = [c for c in frame.columns if not c.endswith("__observed") and c != "segment_id"]
    return frame[keep]


def iter_segments(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """按 segment_id 拆分连续时间段并按时间正序返回。"""
    if "segment_id" not in frame.columns:
        return [("default", frame.sort_values("timestamp").reset_index(drop=True))]
    segs = []
    for seg_id, grp in frame.groupby("segment_id", sort=False):
        g = grp.sort_values("timestamp").reset_index(drop=True)
        segs.append((str(seg_id), g))
    segs.sort(key=lambda item: item[1]["timestamp"].iloc[0])
    return segs


def last_valid_value(context: pd.DataFrame, target: str) -> float | None:
    """返回输入窗口内最后一个有效观测值（兼顾 NaN 与 `<target>__observed` 掩码）。"""
    series = context[target]
    valid = series.notna()
    obs_col = observed_col_name(target)
    if obs_col in context.columns:
        valid = valid & context[obs_col].astype(bool)
    if not valid.any():
        return None
    return float(series.loc[valid].iloc[-1])


def score(y: np.ndarray, yhat: np.ndarray, baseline: float) -> dict:
    if len(y) == 0:
        return {}
    mae = float(np.mean(np.abs(y - yhat)))
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    base = np.full_like(y, baseline, dtype=float)
    mae_base = float(np.mean(np.abs(y - base)))
    rmse_base = float(np.sqrt(np.mean((y - base) ** 2)))
    return {
        "n": int(len(y)),
        "mae": mae,
        "rmse": rmse,
        "persistence_mae": mae_base,
        "persistence_rmse": rmse_base,
        "mae_skill": 1.0 - mae / mae_base if mae_base else None,
        "rmse_skill": 1.0 - rmse / rmse_base if rmse_base else None,
    }


def score_target_horizon(
    pred_df: pd.DataFrame,
    future_df: pd.DataFrame,
    target: str,
    baseline: float,
    horizon_buckets: dict[str, int] | None = None,
    eval_grid_freq: str | None = None,
) -> dict | None:
    """按真实时间步分桶评估单目标预测结果，绝不先 dropna 再切片；可选统一聚合到 eval_grid_freq。"""
    obs_col = observed_col_name(target)
    future_cols = ["timestamp", target] + ([obs_col] if obs_col in future_df.columns else [])
    actual = future_df[future_cols].copy().sort_values("timestamp").reset_index(drop=True)
    actual = actual.rename(columns={target: "y"})

    pred_sub = pred_df[["timestamp", "yhat"]].copy()
    # 以完整规则 future 时间网格为左表，确保行号精确对应时间步偏移。
    aligned = actual.merge(pred_sub, on="timestamp", how="left")
    if obs_col in aligned.columns:
        aligned["observed"] = aligned[obs_col].astype(bool)
    else:
        aligned["observed"] = aligned["y"].notna()

    if eval_grid_freq is not None:
        # 统一分辨率评估网格（右闭右标）：只有网格内所有子步均有真实观测或至少 1 观测时才聚合。
        tmp = aligned.copy()
        tmp["y_obs"] = tmp["y"].where(tmp["observed"], np.nan)
        tmp = tmp.set_index("timestamp")
        agg = tmp[["y_obs", "yhat"]].resample(eval_grid_freq, closed="right", label="right").mean()
        aligned = agg.reset_index().rename(columns={"y_obs": "y"})
        aligned["observed"] = aligned["y"].notna()
        eval_freq = pd.Timedelta(eval_grid_freq)
        buckets_cfg = horizon_buckets if horizon_buckets is not None else horizon_buckets_for_freq(eval_freq)
    else:
        if horizon_buckets is not None:
            buckets_cfg = horizon_buckets
        elif len(aligned) >= 2:
            buckets_cfg = horizon_buckets_for_freq(aligned["timestamp"].iloc[1] - aligned["timestamp"].iloc[0])
        else:
            buckets_cfg = HORIZON_BUCKETS

    valid_all = aligned["y"].notna() & aligned["yhat"].notna() & aligned["observed"].astype(bool)
    if not valid_all.any():
        return None

    total_steps = len(aligned)
    bucket_scores: dict[str, dict] = {}
    for name, steps in buckets_cfg.items():
        if steps > total_steps:
            continue
        sub = aligned.iloc[:steps]
        mask = valid_all.iloc[:steps].to_numpy()
        if not mask.any():
            continue
        bucket_scores[name] = score(
            sub["y"].to_numpy(dtype=float)[mask],
            sub["yhat"].to_numpy(dtype=float)[mask],
            baseline,
        )

    mask_all = valid_all.to_numpy()
    overall = score(
        aligned["y"].to_numpy(dtype=float)[mask_all],
        aligned["yhat"].to_numpy(dtype=float)[mask_all],
        baseline,
    )
    return {
        "buckets": bucket_scores,
        "overall": overall,
    }


def main() -> int:
    args = parse_args()
    from chronos import Chronos2Pipeline

    frame = pd.read_parquet(args.input)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_localize(None)
    segments = iter_segments(frame)
    if args.segment_id is not None:
        segments = [(sid, sdf) for sid, sdf in segments if sid == args.segment_id]
        if not segments:
            raise SystemExit(f"segment_id={args.segment_id} not found in {args.input}")

    start_after_ts = None
    if args.start_after:
        start_after_ts = pd.Timestamp(args.start_after)
        if start_after_ts.tzinfo is not None:
            start_after_ts = start_after_ts.tz_convert("UTC").tz_localize(None)

    pipeline = Chronos2Pipeline.from_pretrained(
        args.model, device_map=args.device, local_files_only=args.local_files_only
    )
    results = []
    skipped_no_context_obs = 0
    freq = None
    for sid, seg_df in segments:
        freq = assert_regular_grid(seg_df["timestamp"])
        print(
            f"segment={sid} rows={len(seg_df)} freq={freq} "
            f"range={seg_df['timestamp'].min()} .. {seg_df['timestamp'].max()}"
        )
        if args.origin:
            origin = pd.Timestamp(args.origin)
            if origin.tzinfo is not None:
                origin = origin.tz_convert("UTC").tz_localize(None)
        else:
            origin = seg_df["timestamp"].max() - freq * args.horizon_points
        origins = [origin]
        if args.stride_points > 0:
            origins = [
                origin - freq * args.stride_points * i
                for i in range(args.num_origins)
            ][::-1]

        for origin in origins:
            context = seg_df[seg_df["timestamp"] <= origin].tail(args.context_points).copy()
            if len(context) < args.context_points:
                print(f"skip segment={sid} origin {origin}: context only {len(context)} points")
                continue
            # 严格校验输入上下文起点 >= start_after（无训练/验证边界泄漏）。
            if start_after_ts is not None and context["timestamp"].iloc[0] < start_after_ts:
                continue
            future = seg_df[seg_df["timestamp"] > origin].head(args.horizon_points).copy()
            if len(future) < args.horizon_points:
                print(f"warn segment={sid} origin {origin}: only {len(future)} future points available")
            if future.empty:
                continue

            model_context = drop_observed_columns(context)
            prediction = pipeline.predict_df(
                model_context,
                prediction_length=len(future),
                quantile_levels=[0.1, 0.5, 0.9],
                id_column="item_id",
                timestamp_column="timestamp",
                target=args.targets,
                batch_size=args.batch_size,
            )
            prediction["timestamp"] = pd.to_datetime(prediction["timestamp"], utc=True).dt.tz_localize(None)

            for target in args.targets:
                baseline = last_valid_value(context, target)
                if baseline is None:
                    skipped_no_context_obs += 1
                    print(f"skip segment={sid} origin {origin} target={target}: no valid observed value in context")
                    continue
                pred = prediction[prediction["target_name"] == target][
                    ["timestamp", "predictions", "0.1", "0.5", "0.9"]
                ].rename(columns={"predictions": "yhat"})
                scored = score_target_horizon(
                    pred,
                    future,
                    target,
                    baseline,
                    horizon_buckets=None,
                    eval_grid_freq=args.eval_grid_freq,
                )
                if scored is None:
                    continue
                record = {
                    "segment_id": sid,
                    "origin": origin.isoformat(),
                    "target": target,
                    "baseline_last_value": baseline,
                    "buckets": scored["buckets"],
                    "overall": scored["overall"],
                }
                results.append(record)
                print(
                    f"{sid} {origin} {target}: overall MAE={record['overall']['mae']:.4f} "
                    f"skill={record['overall']['mae_skill']}"
                )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "input": args.input,
        "model": args.model,
        "context_points": args.context_points,
        "horizon_points": args.horizon_points,
        "freq": str(freq),
        "eval_grid_freq": args.eval_grid_freq,
        "start_after": args.start_after,
        "skipped_no_context_obs": skipped_no_context_obs,
        "results": results,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
