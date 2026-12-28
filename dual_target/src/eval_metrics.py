#!/usr/bin/env python3
"""统一评测指标与防发散诊断模块（支持分步长、分机型切片、趋势命中率与逐起点配对检验）。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

# 10 分钟分辨率下的标准累计预测桶
HORIZON_BUCKETS_10M = [
    ("1h", 6),
    ("3h", 18),
    ("6h", 36),
    ("12h", 72),
    ("24h", 144),
    ("48h", 288),
]


def _safe_skill(mae: float, base_mae: float) -> float | None:
    if base_mae is None or not math.isfinite(base_mae) or base_mae <= 1e-12:
        return None
    if mae is None or not math.isfinite(mae):
        return None
    return float(1.0 - mae / base_mae)


def _compute_slice_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid: np.ndarray,
    p0: np.ndarray,
    target_name: str,
) -> dict:
    """对给定样本子集计算分步长 MAE/RMSE/Skill、Bias、误差增长率与趋势方向命中率。

    所有输入形状为 [N, H]（p0 为 [N]）。
    """
    n_samples, pred_len = y_true.shape
    if n_samples == 0:
        return {"n_origins": 0, "buckets": {}, "divergence": {}}

    p0_mat = p0[:, None]
    abs_err_m = np.abs(y_pred - y_true)
    sq_err_m = (y_pred - y_true) ** 2
    bias_err_m = y_pred - y_true
    abs_err_p = np.abs(p0_mat - y_true)

    dir_thr = 0.3 if "H13" in target_name else 3.0

    buckets = {}
    for bname, blen in HORIZON_BUCKETS_10M:
        if blen > pred_len:
            continue
        vm = valid[:, :blen]
        total_pts = int(vm.sum())
        if total_pts == 0:
            continue
        mae_m = float(abs_err_m[:, :blen][vm].mean())
        rmse_m = float(np.sqrt(sq_err_m[:, :blen][vm].mean()))
        bias_m = float(bias_err_m[:, :blen][vm].mean())
        mae_p = float(abs_err_p[:, :blen][vm].mean())

        # 逐起点 Skill（过滤 base_mae 过小的除零噪声起点）与胜率
        own_skills = []
        wins = 0
        losses = 0
        ties = 0
        dir_total = 0
        dir_hit = 0
        for i in range(n_samples):
            vi = vm[i]
            if not vi.any():
                continue
            em = float(abs_err_m[i, :blen][vi].mean())
            ep = float(abs_err_p[i, :blen][vi].mean())
            if em < ep - 1e-12:
                wins += 1
            elif em > ep + 1e-12:
                losses += 1
            else:
                ties += 1
            if ep > 1e-6:
                own_skills.append(1.0 - em / ep)
            # 趋势方向命中率：比较末段（最后 10% 或最后 6 步）均值相对 p0 的变化方向
            tail_w = max(1, min(6, blen))
            vt = valid[i, blen - tail_w : blen]
            if vt.any() and math.isfinite(p0[i]):
                true_d = float(y_true[i, blen - tail_w : blen][vt].mean() - p0[i])
                pred_d = float(y_pred[i, blen - tail_w : blen][vt].mean() - p0[i])
                if abs(true_d) >= dir_thr:
                    dir_total += 1
                    if true_d * pred_d > 0:
                        dir_hit += 1

        buckets[bname] = {
            "steps": blen,
            "points": total_pts,
            "mae": round(mae_m, 6),
            "rmse": round(rmse_m, 6),
            "bias": round(bias_m, 6),
            "persistence_mae": round(mae_p, 6),
            "mae_skill": round(_safe_skill(mae_m, mae_p), 6) if _safe_skill(mae_m, mae_p) is not None else None,
            "median_own_skill": round(float(np.median(own_skills)), 6) if own_skills else None,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "win_rate": round(wins / max(wins + losses + ties, 1), 6),
            "dir_events": dir_total,
            "dir_hit_rate": round(dir_hit / dir_total, 6) if dir_total > 0 else None,
        }

    # 防发散指标：首段（0-25% 或前 6h）vs 末段（最后 25% 或后 6h）MAE 之比
    seg_len = min(36, max(6, pred_len // 4))
    vm_head = valid[:, :seg_len]
    vm_tail = valid[:, pred_len - seg_len : pred_len]
    head_mae = float(abs_err_m[:, :seg_len][vm_head].mean()) if vm_head.any() else None
    tail_mae = float(abs_err_m[:, pred_len - seg_len : pred_len][vm_tail].mean()) if vm_tail.any() else None
    head_pm = float(abs_err_p[:, :seg_len][vm_head].mean()) if vm_head.any() else None
    tail_pm = float(abs_err_p[:, pred_len - seg_len : pred_len][vm_tail].mean()) if vm_tail.any() else None
    divergence = {
        "seg_steps": seg_len,
        "head_mae": round(head_mae, 6) if head_mae is not None else None,
        "tail_mae": round(tail_mae, 6) if tail_mae is not None else None,
        "tail_to_head_ratio": round(tail_mae / head_mae, 4) if (head_mae and head_mae > 1e-9 and tail_mae is not None) else None,
        "persistence_tail_to_head_ratio": round(tail_pm / head_pm, 4) if (head_pm and head_pm > 1e-9 and tail_pm is not None) else None,
    }
    return {"n_origins": int(n_samples), "buckets": buckets, "divergence": divergence}


def evaluate_predictions(
    origins: list[dict],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid: np.ndarray,
    p0: np.ndarray,
    target_name: str,
    meta: dict | None = None,
) -> dict:
    """生成完整分切片评测报告（ALL / X450_FAMILY / X880 / 逐机台）。"""
    assert len(origins) == y_true.shape[0] == y_pred.shape[0] == valid.shape[0] == p0.shape[0]
    groups = np.array([o["group"] for o in origins])
    hosts = np.array([o["host"] for o in origins])

    slices = {
        "ALL": _compute_slice_metrics(y_true, y_pred, valid, p0, target_name),
    }
    for gname in ("X450_FAMILY", "X880"):
        idx = np.where(groups == gname)[0]
        if len(idx) > 0:
            slices[gname] = _compute_slice_metrics(y_true[idx], y_pred[idx], valid[idx], p0[idx], target_name)


    per_host = {}
    for h in sorted(set(hosts.tolist())):
        ih = np.where(hosts == h)[0]
        per_host[h] = _compute_slice_metrics(y_true[ih], y_pred[ih], valid[ih], p0[ih], target_name)

    report = {
        "target": target_name,
        "pred_len": int(y_true.shape[1]),
        "n_origins": int(len(origins)),
        "slices": slices,
        "per_host": per_host,
    }
    if meta:
        report["meta"] = meta
    return report


def save_eval_bundle(
    out_dir: Path,
    prefix: str,
    origins: list[dict],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid: np.ndarray,
    p0: np.ndarray,
    target_name: str,
    extra_arrays: dict[str, np.ndarray] | None = None,
    meta: dict | None = None,
) -> dict:
    """统一保存 `<prefix>_preds.npz` 与 `<prefix>_metrics.json`。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "y_true": y_true.astype(np.float32),
        "y_pred": y_pred.astype(np.float32),
        "valid": valid.astype(bool),
        "p0": p0.astype(np.float32),
    }
    if extra_arrays:
        for k, v in extra_arrays.items():
            arrays[k] = v.astype(np.float32)
    np.savez_compressed(out_dir / f"{prefix}_preds.npz", **arrays)

    report = evaluate_predictions(origins, y_true, y_pred, valid, p0, target_name, meta=meta)
    (out_dir / f"{prefix}_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def paired_compare(
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    y_true: np.ndarray,
    valid: np.ndarray,
    horizon_steps: int,
) -> dict:
    """逐起点配对检验：比较模型 A vs 模型 B 在指定步长内的 MAE 胜负与平均差值。"""
    n = y_true.shape[0]
    wins_a = wins_b = ties = 0
    deltas = []
    for i in range(n):
        vi = valid[i, :horizon_steps]
        if not vi.any():
            continue
        ea = float(np.abs(preds_a[i, :horizon_steps][vi] - y_true[i, :horizon_steps][vi]).mean())
        eb = float(np.abs(preds_b[i, :horizon_steps][vi] - y_true[i, :horizon_steps][vi]).mean())
        d = ea - eb  # 负值表示 A 更优
        deltas.append(d)
        if d < -1e-12:
            wins_a += 1
        elif d > 1e-12:
            wins_b += 1
        else:
            ties += 1
    return {
        "n": len(deltas),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "mean_delta_mae_a_minus_b": round(float(np.mean(deltas)), 6) if deltas else None,
        "median_delta_mae_a_minus_b": round(float(np.median(deltas)), 6) if deltas else None,
    }


def load_origin_arrays(
    data_dir: Path,
    origins: list[dict],
    target_name: str,
    feature_cols: list[str],
) -> tuple[list[pd.DataFrame], np.ndarray, np.ndarray, np.ndarray]:
    """按评估起点列表精确提取 (context_df列表, y_true, valid, p0)。"""
    from features_12 import observed_col_name

    obs_col = observed_col_name(target_name)
    cache: dict[tuple[str, str], pd.DataFrame] = {}
    hosts_needed = sorted(set(o["host"] for o in origins))
    for h in hosts_needed:
        df = pd.read_parquet(data_dir / f"{h}_printing_12f_10min.parquet")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        for seg_id, grp in df.groupby("segment_id", sort=False):
            cache[(h, str(seg_id))] = grp.sort_values("timestamp").reset_index(drop=True)

    contexts: list[pd.DataFrame] = []
    pred_len = int(origins[0]["pred_len"])
    y_true = np.full((len(origins), pred_len), np.nan, dtype=np.float32)
    valid = np.zeros((len(origins), pred_len), dtype=bool)
    p0 = np.full((len(origins),), np.nan, dtype=np.float32)

    for i, o in enumerate(origins):
        grp = cache[(o["host"], o["segment_id"])]
        st = int(o["start_idx"])
        sl = int(o["seq_len"])
        pl = int(o["pred_len"])
        ctx = grp.iloc[st : st + sl][["item_id", "segment_id", "timestamp"] + feature_cols + [obs_col]].copy()
        fut = grp.iloc[st + sl : st + sl + pl]
        contexts.append(ctx)
        yt = fut[target_name].to_numpy(dtype=np.float32)
        vm = fut[obs_col].to_numpy(dtype=bool) & np.isfinite(yt)
        y_true[i] = np.where(vm, yt, np.nan)
        valid[i] = vm
        # 最后一个真实观测点作为严格因果 Persistence 基线
        ctx_t = ctx[target_name].to_numpy(dtype=np.float32)
        ctx_m = ctx[obs_col].to_numpy(dtype=bool) & np.isfinite(ctx_t)
        valid_pos = np.flatnonzero(ctx_m)
        if len(valid_pos) == 0:
            raise ValueError(f"起点 {o} 上下文中无有效目标观测点")
        p0[i] = float(ctx_t[valid_pos[-1]])

    return contexts, y_true, valid, p0
