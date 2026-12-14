#!/usr/bin/env python3
"""全厂 5min 细分辨率模型（Model_U_5min_6h & Model_U_5min_24h）GPU 缓存采集 + 嵌套 LOHO-CV 门控止血 + 30min 同场 PK。

两子命令：
1. `collect`（GPU 一次性推理缓存）：
   - 严格锁定起点与 Model_U_30min 100% 对齐（默认 latest=2026-12-11T00:00:00，每 12h 倒推：
     val 17 台每台 15 起点 = 255；test 5 台每台 73 起点 = 365）。
   - 同时推理 `ZS_5min_6h` (288->72)、`Model_U_5min_6h` (288->72) 与 `Model_U_5min_24h` (288->288)
     的五分位数 `[0.1, 0.25, 0.5, 0.75, 0.9]`，保存原生 5min 真值（288 步）与严格因果三态工况。
2. `evaluate`（本地嵌套 LOHO-CV 门控 + 5 台隔离盲测 + 跨分辨率 30min 同场 PK）：
   - 在原生 5min 实时基准（p0_5m）上评估 15m / 30m / 1h / 2h / 6h (/ 12h / 24h) 全桶；
   - 拆解 5 台单机台、三工况、2026-12 纯外推、白班/晚班、显著波动事件子集（>=5 mBar）及变化方向命中率；
   - 若提供 `--cache-30m-dir`，将 5min 模型预测聚合到 30min 公共网格，按 (host, origin) 与 `Model_U_30min`
     做完全同起点的 1h / 6h 跨分辨率绝对 MAE 与配对胜负 PK。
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
from regime_gated_blend import classify_regime  # noqa: E402
from run_baseline import assert_regular_grid, drop_observed_columns, iter_segments, last_valid_value  # noqa: E402

QUANTILE_LEVELS = [0.1, 0.25, 0.5, 0.75, 0.9]
QUANTILE_KEYS = ["q10", "q25", "q50", "q75", "q90"]
REGIME3_NAMES = ("idle", "active_steady", "active_trans")

# 5min 网格下的非重叠分段与累计桶（每步 5 分钟：15m=3, 30m=6, 1h=12, 2h=24, 6h=72, 12h=144, 24h=288）
SEGMENTS_5M_6H = [
    ("0_15m", 0, 3),
    ("15_30m", 3, 6),
    ("30m_1h", 6, 12),
    ("1_2h", 12, 24),
    ("2_6h", 24, 72),
]

SEGMENTS_5M_24H = SEGMENTS_5M_6H + [
    ("6_12h", 72, 144),
    ("12_24h", 144, 288),
]

CUM_BUCKETS_5M_6H = [
    ("15m", 3),
    ("30m", 6),
    ("1h", 12),
    ("2h", 24),
    ("6h", 72),
]

CUM_BUCKETS_5M_24H = CUM_BUCKETS_5M_6H + [
    ("12h", 144),
    ("24h", 288),
]


def _extract_aligned_arrays(
    pred_df: pd.DataFrame,
    future_df: pd.DataFrame,
    target: str,
    expected_len: int,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """将 5min 原生预测与真值按未来完整规则网格对齐。"""
    obs_col = observed_col_name(target)
    cols = ["timestamp", target] + ([obs_col] if obs_col in future_df.columns else [])
    actual = future_df[cols].copy().sort_values("timestamp").reset_index(drop=True)
    actual = actual.rename(columns={target: "y"})

    rename_map = {"predictions": "mean"}
    for qv, qk in zip(QUANTILE_LEVELS, QUANTILE_KEYS):
        if str(qv) in pred_df.columns:
            rename_map[str(qv)] = qk
    pred_sub = pred_df[["timestamp"] + list(rename_map.keys())].rename(columns=rename_map)

    merged = actual.merge(pred_sub, on="timestamp", how="left")
    if len(merged) < expected_len:
        raise ValueError(f"Expected {expected_len} future rows, got {len(merged)}")
    merged = merged.iloc[:expected_len].reset_index(drop=True)

    y_true = merged["y"].to_numpy(dtype=np.float64)
    if obs_col in merged.columns:
        valid = merged[obs_col].astype(bool).to_numpy() & np.isfinite(y_true)
    else:
        valid = np.isfinite(y_true)

    preds: dict[str, np.ndarray] = {}
    for k in ["q10", "q50", "q90"]:
        col = k if k in merged.columns else "mean"
        arr = merged[col].to_numpy(dtype=np.float64)
        preds[k] = arr
        valid = valid & np.isfinite(arr)
    return y_true, preds, valid


def collect_5min_predictions(
    pipe_zs,
    pipe_6h,
    pipe_24h,
    data_dir: Path,
    hosts: list[str],
    target: str,
    segment_id: str,
    latest_origin: str,
    start_after: str,
    num_origins: int,
    batch_size: int,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """在严格锁定的 12h 滚动起点上一次性推理 ZS_5min_6h / Model_U_5min_6h / Model_U_5min_24h。"""
    latest_ts = pd.Timestamp(latest_origin)
    start_after_ts = pd.Timestamp(start_after)
    for ts in (latest_ts, start_after_ts):
        if ts.tzinfo is not None:
            raise ValueError("Timestamps must be tz-naive UTC strings matching parquet")

    origins_all = [latest_ts - pd.Timedelta(hours=12) * i for i in range(num_origins)][::-1]
    meta_rows: list[dict] = []
    arrays: dict[str, list[np.ndarray]] = {
        "y_true": [],
        "valid": [],
        **{f"{m}_{q}": [] for m in ("zs6", "m6", "m24") for q in ("q10", "q50", "q90")},
    }

    for host in hosts:
        path = data_dir / f"{host}_fleet_17f_5min.parquet"
        frame = pd.read_parquet(path)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_localize(None)
        seg_map = dict(iter_segments(frame))
        if segment_id not in seg_map:
            continue
        seg_df = seg_map[segment_id]
        freq = assert_regular_grid(seg_df["timestamp"])
        if freq != pd.Timedelta("5min"):
            raise ValueError(f"Expected 5min grid for {host}, got {freq}")

        added = 0
        for origin in origins_all:
            ctx = seg_df[seg_df["timestamp"] <= origin].tail(288).copy()
            fut24 = seg_df[seg_df["timestamp"] > origin].head(288).copy()
            if len(ctx) < 288 or len(fut24) < 288:
                continue
            if ctx["timestamp"].iloc[0] < start_after_ts:
                continue
            p0 = last_valid_value(ctx, target)
            if p0 is None:
                continue
            regime = classify_regime(ctx, target, freq)
            model_ctx = drop_observed_columns(ctx)

            # 分别推理 6h (72 步) 与 24h (288 步)
            p_zs = pipe_zs.predict_df(
                model_ctx,
                prediction_length=72,
                quantile_levels=QUANTILE_LEVELS,
                id_column="item_id",
                timestamp_column="timestamp",
                target=[target],
                batch_size=batch_size,
            )
            p_zs["timestamp"] = pd.to_datetime(p_zs["timestamp"], utc=True).dt.tz_localize(None)
            y72_zs, d_zs, v72_zs = _extract_aligned_arrays(
                p_zs[p_zs["target_name"] == target], fut24.iloc[:72], target, 72
            )

            p_m6 = pipe_6h.predict_df(
                model_ctx,
                prediction_length=72,
                quantile_levels=QUANTILE_LEVELS,
                id_column="item_id",
                timestamp_column="timestamp",
                target=[target],
                batch_size=batch_size,
            )
            p_m6["timestamp"] = pd.to_datetime(p_m6["timestamp"], utc=True).dt.tz_localize(None)
            _, d_m6, v72_m6 = _extract_aligned_arrays(
                p_m6[p_m6["target_name"] == target], fut24.iloc[:72], target, 72
            )

            p_m24 = pipe_24h.predict_df(
                model_ctx,
                prediction_length=288,
                quantile_levels=QUANTILE_LEVELS,
                id_column="item_id",
                timestamp_column="timestamp",
                target=[target],
                batch_size=batch_size,
            )
            p_m24["timestamp"] = pd.to_datetime(p_m24["timestamp"], utc=True).dt.tz_localize(None)
            y288, d_m24, v288 = _extract_aligned_arrays(
                p_m24[p_m24["target_name"] == target], fut24, target, 288
            )

            valid = v288.copy()
            valid[:72] = valid[:72] & v72_zs & v72_m6
            if not valid[:72].any():
                continue

            arrays["y_true"].append(y288.astype(np.float32))
            arrays["valid"].append(valid.astype(np.bool_))
            for q in ("q10", "q50", "q90"):
                arrays[f"zs6_{q}"].append(d_zs[q].astype(np.float32))
                arrays[f"m6_{q}"].append(d_m6[q].astype(np.float32))
                arrays[f"m24_{q}"].append(d_m24[q].astype(np.float32))

            meta_rows.append(
                {
                    "host": host,
                    "segment_id": segment_id,
                    "origin": origin.isoformat(),
                    "origin_hour_utc": int(origin.hour),
                    "p0_5m": float(p0),
                    "regime_2": regime["regime_2"],
                    "regime_3": regime["regime_3"],
                    "fan_on_2h": regime["fan_on_2h"],
                    "fan_hz_2h": regime["fan_hz_2h"],
                    "ctx_std_6h": regime["ctx_std_6h"],
                }
            )
            added += 1
        print(f"  collected {host}: +{added} (total={len(meta_rows)})", flush=True)

    packed = {k: np.stack(v, axis=0) for k, v in arrays.items()}
    return meta_rows, packed


def save_5m_cache(cache_dir: Path, split_name: str, meta_rows: list[dict], packed: dict[str, np.ndarray]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{split_name}_meta.json").write_text(
        json.dumps(meta_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(cache_dir / f"{split_name}_arrays.npz", **packed)


def load_5m_cache(cache_dir: Path, split_name: str) -> list[dict]:
    meta_rows = json.loads((cache_dir / f"{split_name}_meta.json").read_text(encoding="utf-8"))
    npz = np.load(cache_dir / f"{split_name}_arrays.npz")
    samples = []
    for idx, meta in enumerate(meta_rows):
        rec = dict(meta)
        rec["y_true"] = npz["y_true"][idx].astype(np.float64)
        rec["valid"] = npz["valid"][idx].astype(bool)
        for m in ("zs6", "m6", "m24"):
            for q in ("q10", "q50", "q90"):
                rec[f"{m}_{q}"] = npz[f"{m}_{q}"][idx].astype(np.float64)
        samples.append(rec)
    return samples


# ============================================================================
# 5min 门控拟合、评估、波动事件命中率与 30min 同场 PK
# ============================================================================

def _search_best_w_1d(y: np.ndarray, p: np.ndarray, a: np.ndarray, w_max: float = 1.0, step: float = 0.02) -> float:
    grid = np.round(np.arange(0.0, w_max + 1e-9, step), 4)
    if len(grid) == 0:
        return 0.0
    preds = a[None, :] + grid[:, None] * (p - a)[None, :]
    maes = np.mean(np.abs(y[None, :] - preds), axis=1)
    best_idx = int(np.argmin(maes))
    if maes[best_idx] >= maes[0] - 1e-12:
        return 0.0
    return float(grid[best_idx])


def _collect_seg(samples: list[dict], a: int, b: int, pred_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    y_l, p_l, a_l = [], [], []
    for s in samples:
        m = s["valid"][a:b]
        if not m.any():
            continue
        y_l.append(s["y_true"][a:b][m])
        p_l.append(s[pred_key][a:b][m])
        a_l.append(np.full(int(m.sum()), float(s["p0_5m"]), dtype=np.float64))
    if not y_l:
        return None
    return np.concatenate(y_l), np.concatenate(p_l), np.concatenate(a_l)


def fit_5min_policy(
    samples: list[dict],
    prefix: str,
    segments: list[tuple[str, int, int]],
    cv_gated: bool = True,
    monotonic: bool = True,
    min_cv_skill_margin: float = 0.001,
    min_host_win_frac: float = 0.5,
) -> dict:
    """拟合 5min 分段单调门控收缩策略（严格使用训练机内层 LOHO-CV 逐段把关）。"""
    pred_key = f"{prefix}_q50"
    weights: dict[str, dict[str, float]] = {}
    diagnostics: dict[str, dict[str, dict]] = {}

    for gname in REGIME3_NAMES:
        gsamples = [s for s in samples if s["regime_3"] == gname]
        weights[gname] = {}
        diagnostics[gname] = {}
        hosts = sorted({s["host"] for s in gsamples})

        for seg_idx, (seg_name, a, b) in enumerate(segments):
            arr = _collect_seg(gsamples, a, b, pred_key)
            if arr is None:
                weights[gname][seg_name] = 0.0
                diagnostics[gname][seg_name] = {"n_samples": 0, "kept": False}
                continue

            w_upper = 1.0
            if monotonic and seg_idx > 0:
                prev_name = segments[seg_idx - 1][0]
                if gname == "active_steady":
                    # 稳态打印允许 0_15m..1_2h..2_6h 各自捕捉短中期信号，仅对 6h 之后强制单调递减
                    if a >= 72:
                        w_upper = weights[gname][prev_name]
                else:
                    w_upper = weights[gname][prev_name]

            if w_upper <= 1e-9:
                weights[gname][seg_name] = 0.0
                diagnostics[gname][seg_name] = {"n_samples": len(gsamples), "kept": False, "reason": "monotonic_cap_zero"}
                continue

            w_full = _search_best_w_1d(arr[0], arr[1], arr[2], w_max=w_upper)
            if not cv_gated or w_full <= 1e-9 or len(hosts) < 3:
                weights[gname][seg_name] = w_full
                diagnostics[gname][seg_name] = {"n_samples": len(gsamples), "w_raw": w_full, "kept": w_full > 0}
                continue

            oof_ae = 0.0
            base_ae = 0.0
            host_wins = 0
            host_evals = 0
            for held in hosts:
                tr_g = [s for s in gsamples if s["host"] != held]
                va_g = [s for s in gsamples if s["host"] == held]
                tr_arr = _collect_seg(tr_g, a, b, pred_key)
                va_arr = _collect_seg(va_g, a, b, pred_key)
                if tr_arr is None or va_arr is None:
                    continue
                wf = _search_best_w_1d(tr_arr[0], tr_arr[1], tr_arr[2], w_max=w_upper)
                pred_va = va_arr[2] + wf * (va_arr[1] - va_arr[2])
                em = float(np.abs(va_arr[0] - pred_va).sum())
                eb = float(np.abs(va_arr[0] - va_arr[2]).sum())
                oof_ae += em
                base_ae += eb
                if eb > 0:
                    host_evals += 1
                    if em < eb - 1e-12:
                        host_wins += 1

            cv_skill = 1.0 - oof_ae / base_ae if base_ae > 0 else -1.0
            win_frac = host_wins / max(host_evals, 1)
            passed = (cv_skill >= min_cv_skill_margin) and (win_frac >= min_host_win_frac)
            weights[gname][seg_name] = w_full if passed else 0.0
            diagnostics[gname][seg_name] = {
                "n_samples": len(gsamples),
                "n_hosts": host_evals,
                "w_raw": w_full,
                "cv_skill": cv_skill,
                "host_win_frac": win_frac,
                "kept": passed,
            }

    return {
        "type": "5min_single",
        "prefix": prefix,
        "segments": segments,
        "weights": weights,
        "uncertainty": {"alpha": 0.0, "cap": None, "iqr_ref": 10.0},
        "diagnostics": diagnostics,
    }


def apply_5min_policy_to_sample(sample: dict, policy: dict) -> np.ndarray:
    prefix = policy["prefix"]
    segments = policy["segments"]
    horizon_len = segments[-1][2]
    if policy.get("is_raw"):
        return sample[f"{prefix}_q50"][:horizon_len].copy()

    w_map = policy["weights"][sample["regime_3"]]
    p0 = float(sample["p0_5m"])
    q50 = sample[f"{prefix}_q50"][:horizon_len]
    delta = q50 - p0

    unc = policy.get("uncertainty", {})
    alpha = float(unc.get("alpha", 0.0))
    cap = unc.get("cap")
    iqr_ref = float(unc.get("iqr_ref", 10.0))

    if alpha > 0.0:
        iqr = np.maximum(sample[f"{prefix}_q90"][:horizon_len] - sample[f"{prefix}_q10"][:horizon_len], 0.0)
        conf = 1.0 / (1.0 + alpha * (iqr / max(iqr_ref, 1e-6)) ** 2)
    else:
        conf = np.ones_like(delta)

    delta_eff = float(cap) * np.tanh(delta / float(cap)) if (cap is not None and float(cap) > 0.0) else delta
    out = np.full(horizon_len, p0, dtype=np.float64)
    for seg_name, a, b in segments:
        out[a:b] = p0 + float(w_map[seg_name]) * conf[a:b] * delta_eff[a:b]
    return out


def fit_5min_uncertainty(
    samples: list[dict],
    base_policy: dict,
    eval_buckets: list[tuple[str, int]],
) -> dict:
    """利用 kept_mask 加速内层 LOHO-CV 搜索 q90-q10 不确定性衰减与残差软限幅。"""
    prefix = base_policy["prefix"]
    segments = base_policy["segments"]
    horizon_len = segments[-1][2]

    iqr_vals = []
    for s in samples:
        m = s["valid"][:horizon_len]
        if m.any():
            iqr_vals.append(np.maximum(s[f"{prefix}_q90"][:horizon_len][m] - s[f"{prefix}_q10"][:horizon_len][m], 0.0))
    iqr_ref = max(float(np.median(np.concatenate(iqr_vals))) if iqr_vals else 10.0, 1.0)

    hosts = sorted({s["host"] for s in samples})
    if len(hosts) < 3:
        pol = json.loads(json.dumps(base_policy))
        pol["uncertainty"] = {"alpha": 0.0, "cap": None, "iqr_ref": iqr_ref}
        return pol

    kept_mask = {
        g: {seg: (w > 1e-9) for seg, w in segs.items()}
        for g, segs in base_policy["weights"].items()
    }
    fold_policies = {}
    for held in hosts:
        tr = [s for s in samples if s["host"] != held]
        fp = fit_5min_policy(tr, prefix=prefix, segments=segments, cv_gated=False, monotonic=True)
        for g, segs in fp["weights"].items():
            for seg in segs:
                if not kept_mask.get(g, {}).get(seg, False):
                    segs[seg] = 0.0
        fold_policies[held] = fp

    primary_bucket = eval_buckets[-1][0]  # 6h 对 6h 模型, 24h 对 24h 模型
    mid_bucket = "1h"
    best_cfg = (0.0, None)
    best_score = None
    base_prim = None
    base_mid = None

    for alpha in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]:
        for cap in [None, 30.0, 20.0, 15.0, 10.0]:
            oof_preds = []
            for s in samples:
                fp = dict(fold_policies[s["host"]])
                fp["uncertainty"] = {"alpha": alpha, "cap": cap, "iqr_ref": iqr_ref}
                oof_preds.append(apply_5min_policy_to_sample(s, fp))
            ev = evaluate_5min_predictions(samples, oof_preds, eval_buckets)
            mp = ev[primary_bucket]["mae"]
            mm = ev[mid_bucket]["mae"]
            if alpha == 0.0 and cap is None:
                base_prim, base_mid = mp, mm
                best_score = (mp, mm)
                continue
            if base_prim is not None and mp < base_prim - 1e-4:
                cand = (mp, mm)
                if best_score is None or cand < best_score:
                    best_score = cand
                    best_cfg = (alpha, cap)

    pol = json.loads(json.dumps(base_policy))
    pol["uncertainty"] = {
        "alpha": best_cfg[0],
        "cap": best_cfg[1],
        "iqr_ref": iqr_ref,
        "cv_baseline_primary": base_prim,
        "cv_best_primary": best_score[0] if best_score else None,
    }
    return pol


def evaluate_5min_predictions(
    samples: list[dict],
    preds_list: list[np.ndarray],
    buckets: list[tuple[str, int]],
) -> dict:
    report = {}
    for bname, end_idx in buckets:
        n_tot = 0
        ae_sum = 0.0
        bae_sum = 0.0
        se_sum = 0.0
        bse_sum = 0.0
        skills = []
        wins = 0
        ties = 0
        for s, yhat_full in zip(samples, preds_list):
            m = s["valid"][:end_idx]
            if not m.any():
                continue
            y = s["y_true"][:end_idx][m]
            yhat = yhat_full[:end_idx][m]
            base = np.full_like(y, float(s["p0_5m"]), dtype=np.float64)
            err = yhat - y
            berr = base - y
            n_tot += len(y)
            ae_sum += float(np.abs(err).sum())
            bae_sum += float(np.abs(berr).sum())
            se_sum += float((err ** 2).sum())
            bse_sum += float((berr ** 2).sum())
            om = float(np.abs(err).mean())
            ob = float(np.abs(berr).mean())
            if ob > 0:
                skills.append(1.0 - om / ob)
                if om < ob - 1e-12:
                    wins += 1
                elif abs(om - ob) <= 1e-12:
                    ties += 1
        mae = ae_sum / max(n_tot, 1)
        bmae = bae_sum / max(n_tot, 1)
        rmse = math.sqrt(se_sum / max(n_tot, 1))
        brmse = math.sqrt(bse_sum / max(n_tot, 1))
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
            "ties": ties,
        }
    return report


def run_nested_5m_loho_cv(val_samples: list[dict], fit_fn, buckets: list[tuple[str, int]]) -> dict:
    hosts = sorted({s["host"] for s in val_samples})
    oof: list[np.ndarray | None] = [None] * len(val_samples)
    for held in hosts:
        tr = [s for s in val_samples if s["host"] != held]
        pol = fit_fn(tr)
        for idx, s in enumerate(val_samples):
            if s["host"] == held:
                oof[idx] = apply_5min_policy_to_sample(s, pol)
    return evaluate_5min_predictions(val_samples, [p for p in oof if p is not None], buckets)


def evaluate_significant_events(
    samples: list[dict],
    preds_map: dict[str, list[np.ndarray]],
    min_delta_mbar: float = 5.0,
) -> dict:
    """筛选未来 6h 相对 p0_5m 最大实际偏离 >= 5 mBar 的显著波动起点，评估误差与方向命中率。"""
    event_idxs = []
    for i, s in enumerate(samples):
        m = s["valid"][:72]
        if not m.any():
            continue
        max_dev = float(np.max(np.abs(s["y_true"][:72][m] - float(s["p0_5m"]))))
        if max_dev >= min_delta_mbar:
            event_idxs.append(i)

    ev_samples = [samples[i] for i in event_idxs]
    out: dict[str, dict] = {"n_events": len(ev_samples), "threshold_mbar": min_delta_mbar, "strategies": {}}
    for name, plist in preds_map.items():
        ev_preds = [plist[i] for i in event_idxs]
        metrics = evaluate_5min_predictions(ev_samples, ev_preds, CUM_BUCKETS_5M_6H)
        # 1h (idx=11) 与 6h (idx=71) 末段均值方向命中率（只看真实变化幅度 >= 2 mBar 的有效点）
        dir_hits = {}
        for dname, a, b in [("1h_end", 6, 12), ("6h_end", 60, 72)]:
            ok, tot = 0, 0
            for s, p in zip(ev_samples, ev_preds):
                m = s["valid"][a:b]
                if not m.any():
                    continue
                dy_true = float(s["y_true"][a:b][m].mean() - s["p0_5m"])
                dy_pred = float(p[a:b][m].mean() - s["p0_5m"])
                if abs(dy_true) < 2.0:
                    continue
                tot += 1
                if dy_true * dy_pred > 0:
                    ok += 1
            dir_hits[dname] = {"hits": ok, "total": tot, "acc": ok / tot if tot > 0 else None}
        out["strategies"][name] = {"metrics": metrics, "direction_accuracy": dir_hits}
    return out


def cross_resolution_pk_with_30m(
    samples_5m: list[dict],
    preds_5m_map: dict[str, list[np.ndarray]],
    cache_30m_dir: Path,
) -> dict:
    """将 5min 模型预测严格每 6 步聚合到 30min 公共网格，与 Model_U_30min 按 (host, origin) 精准同起点 PK。"""
    import regime_blend_v2 as v2  # noqa: E402

    s30_list = v2.load_split_cache(cache_30m_dir, "test")
    rep30 = json.loads((cache_30m_dir.parent / "regime_blend_v2_report.json").read_text(encoding="utf-8"))
    pol30_pub = rep30["suite_30m_public"]["fitted_policies"]["V2_m30_q50_unc"]
    pol30_rt10 = rep30["suite_10m_realtime"]["fitted_policies"]["V2_m30_q50_unc"]

    p30_pub_all = v2.apply_policy(s30_list, pol30_pub)
    p30_rt10_all = v2.apply_policy(s30_list, pol30_rt10)
    idx30_map = {(s["host"], s["origin"]): i for i, s in enumerate(s30_list)}

    matched_pairs = []
    for i5, s5 in enumerate(samples_5m):
        key = (s5["host"], s5["origin"])
        if key in idx30_map:
            matched_pairs.append((i5, idx30_map[key]))

    def _agg_5m_to_30m_12steps(arr72: np.ndarray) -> np.ndarray:
        return np.nanmean(arr72[:72].reshape(12, 6), axis=1)

    # 分别在 p0_30m 公共基准与 p0_5m 实时基准上对比 1h (2 步) 与 6h (12 步)
    results = {"n_matched_origins": len(matched_pairs), "baselines": {}, "strategies": {}, "paired_tests": {}}

    # 收集对齐的 12 步 30min 真值与 valid mask（要求 30m 缓存的 valid 与 5m 聚合均有效）
    y30_list, valid12_list, p0_30_list, p0_10_list, p0_5_list = [], [], [], [], []
    for i5, i30 in matched_pairs:
        s5, s30 = samples_5m[i5], s30_list[i30]
        # 5min y_true 每 6 步按观测均值聚合（与 30min 公共网格一致）
        y_mat = s5["y_true"][:72].reshape(12, 6)
        v_mat = s5["valid"][:72].reshape(12, 6)
        y_agg = np.where(v_mat.any(axis=1), np.nanmean(np.where(v_mat, y_mat, np.nan), axis=1), np.nan)
        val12 = s30["valid"][:12] & np.isfinite(y_agg)
        y30_list.append(s30["y_true"][:12])
        valid12_list.append(val12)
        p0_30_list.append(float(s30["p0_30m"]))
        p0_10_list.append(float(s30["p0_10m"]))
        p0_5_list.append(float(s5["p0_5m"]))

    pred_vecs_12: dict[str, list[np.ndarray]] = {
        "Persist_30m": [np.full(12, p0, dtype=np.float64) for p0 in p0_30_list],
        "Persist_10m": [np.full(12, p0, dtype=np.float64) for p0 in p0_10_list],
        "Persist_5m": [np.full(12, p0, dtype=np.float64) for p0 in p0_5_list],
        "Model_U_30min_V2_p30anchor": [p30_pub_all[i30][:12] for _, i30 in matched_pairs],
        "Model_U_30min_V2_p10anchor": [p30_rt10_all[i30][:12] for _, i30 in matched_pairs],
    }
    for name_5m, plist in preds_5m_map.items():
        pred_vecs_12[name_5m] = [_agg_5m_to_30m_12steps(plist[i5]) for i5, _ in matched_pairs]

    def _score_on_anchor(preds12: list[np.ndarray], anchor_list: list[float]) -> dict:
        out_b = {}
        for bname, end_k in [("1h", 2), ("6h", 12)]:
            ae, bae, se, wins, tot_o, n_pts = 0.0, 0.0, 0.0, 0, 0, 0
            for y, m, p, a0 in zip(y30_list, valid12_list, preds12, anchor_list):
                mk = m[:end_k]
                if not mk.any():
                    continue
                yk = y[:end_k][mk]
                pk = p[:end_k][mk]
                bk = np.full_like(yk, a0)
                e = float(np.abs(pk - yk).sum())
                eb = float(np.abs(bk - yk).sum())
                ae += e
                bae += eb
                se += float(((pk - yk) ** 2).sum())
                n_pts += len(yk)
                if eb > 0:
                    tot_o += 1
                    if e < eb - 1e-12:
                        wins += 1
            mae = ae / max(n_pts, 1)
            bmae = bae / max(n_pts, 1)
            out_b[bname] = {
                "mae": mae,
                "base_mae": bmae,
                "skill": 1.0 - mae / bmae if bmae > 0 else None,
                "rmse": math.sqrt(se / max(n_pts, 1)),
                "wins": wins,
                "n_origins": tot_o,
            }
        return out_b

    for sname, vecs in pred_vecs_12.items():
        results["strategies"][sname] = {
            "vs_p0_30m": _score_on_anchor(vecs, p0_30_list),
            "vs_p0_5m": _score_on_anchor(vecs, p0_5_list),
        }

    # 逐起点配对胜负：M6_v2_unc vs Model_U_30min_V2_p30anchor & vs Model_U_30min_V2_p10anchor
    if "M6_v2_unc" in pred_vecs_12:
        for ref_name in ("Model_U_30min_V2_p30anchor", "Model_U_30min_V2_p10anchor", "Persist_5m"):
            pair_b = {}
            for bname, end_k in [("1h", 2), ("6h", 12)]:
                wa, wb, ties, ea_sum, eb_sum, n_pts = 0, 0, 0, 0.0, 0.0, 0
                for y, m, pa, pb in zip(y30_list, valid12_list, pred_vecs_12["M6_v2_unc"], pred_vecs_12[ref_name]):
                    mk = m[:end_k]
                    if not mk.any():
                        continue
                    yk = y[:end_k][mk]
                    ea = float(np.abs(pa[:end_k][mk] - yk).sum())
                    eb = float(np.abs(pb[:end_k][mk] - yk).sum())
                    ea_sum += ea
                    eb_sum += eb
                    n_pts += len(yk)
                    if ea < eb - 1e-12:
                        wa += 1
                    elif eb < ea - 1e-12:
                        wb += 1
                    else:
                        ties += 1
                pair_b[bname] = {
                    "wins_5m": wa,
                    "wins_ref": wb,
                    "ties": ties,
                    "mae_5m": ea_sum / max(n_pts, 1),
                    "mae_ref": eb_sum / max(n_pts, 1),
                    "mae_gain": (eb_sum - ea_sum) / max(n_pts, 1),
                }
            results["paired_tests"][f"M6_v2_unc_vs_{ref_name}"] = pair_b
    return results


def cmd_collect(args: argparse.Namespace) -> int:
    from chronos import Chronos2Pipeline

    print("=== [COLLECT 5min] Loading ZS / Model_U_5min_6h / Model_U_5min_24h ===", flush=True)
    pipe_zs = Chronos2Pipeline.from_pretrained(args.zs_model, device_map=args.device, local_files_only=args.local_files_only)
    pipe_6h = Chronos2Pipeline.from_pretrained(args.model_6h, device_map=args.device, local_files_only=args.local_files_only)
    pipe_24h = Chronos2Pipeline.from_pretrained(args.model_24h, device_map=args.device, local_files_only=args.local_files_only)

    print("=== [1/2] Collecting validation hosts (strict time holdout) ===", flush=True)
    val_meta, val_arr = collect_5min_predictions(
        pipe_zs=pipe_zs, pipe_6h=pipe_6h, pipe_24h=pipe_24h,
        data_dir=args.data_dir, hosts=args.val_hosts, target=args.target,
        segment_id=args.segment_id, latest_origin=args.latest_origin,
        start_after=args.val_start_after, num_origins=args.val_num_origins, batch_size=args.batch_size,
    )
    save_5m_cache(args.cache_dir, "val", val_meta, val_arr)

    print("=== [2/2] Collecting 5 isolated blind test hosts ===", flush=True)
    test_meta, test_arr = collect_5min_predictions(
        pipe_zs=pipe_zs, pipe_6h=pipe_6h, pipe_24h=pipe_24h,
        data_dir=args.data_dir, hosts=args.test_hosts, target=args.target,
        segment_id=args.segment_id, latest_origin=args.latest_origin,
        start_after=args.test_start_after, num_origins=args.test_num_origins, batch_size=args.batch_size,
    )
    save_5m_cache(args.cache_dir, "test", test_meta, test_arr)
    print(f"COLLECT_5MIN_DONE val={len(val_meta)} test={len(test_meta)} dir={args.cache_dir}", flush=True)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    val_samples = load_5m_cache(args.cache_dir, "val")
    test_samples = load_5m_cache(args.cache_dir, "test")
    print(f"Loaded 5min cache: val={len(val_samples)}, test={len(test_samples)}", flush=True)

    specs = {
        "ZS_5min_6h_raw": (
            CUM_BUCKETS_5M_6H,
            lambda tr: {"type": "5min_single", "prefix": "zs6", "segments": SEGMENTS_5M_6H, "is_raw": True},
        ),
        "M6_raw": (
            CUM_BUCKETS_5M_6H,
            lambda tr: {"type": "5min_single", "prefix": "m6", "segments": SEGMENTS_5M_6H, "is_raw": True},
        ),
        "M24_raw": (
            CUM_BUCKETS_5M_24H,
            lambda tr: {"type": "5min_single", "prefix": "m24", "segments": SEGMENTS_5M_24H, "is_raw": True},
        ),
        "M6_v2_cvmono": (
            CUM_BUCKETS_5M_6H,
            lambda tr: fit_5min_policy(tr, "m6", SEGMENTS_5M_6H, cv_gated=True, monotonic=True),
        ),
        "M6_v2_unc": (
            CUM_BUCKETS_5M_6H,
            lambda tr: fit_5min_uncertainty(
                tr, fit_5min_policy(tr, "m6", SEGMENTS_5M_6H, cv_gated=True, monotonic=True), CUM_BUCKETS_5M_6H
            ),
        ),
        "M24_v2_cvmono": (
            CUM_BUCKETS_5M_24H,
            lambda tr: fit_5min_policy(tr, "m24", SEGMENTS_5M_24H, cv_gated=True, monotonic=True),
        ),
        "M24_v2_unc": (
            CUM_BUCKETS_5M_24H,
            lambda tr: fit_5min_uncertainty(
                tr, fit_5min_policy(tr, "m24", SEGMENTS_5M_24H, cv_gated=True, monotonic=True), CUM_BUCKETS_5M_24H
            ),
        ),
    }

    val_cv = {}
    fitted_policies = {}
    test_overall = {}
    test_preds: dict[str, list[np.ndarray]] = {}

    for sname, (buckets, fit_fn) in specs.items():
        cv_res = run_nested_5m_loho_cv(val_samples, fit_fn, buckets)
        val_cv[sname] = cv_res
        pol = fit_fn(val_samples)
        fitted_policies[sname] = pol
        tp = [apply_5min_policy_to_sample(s, pol) for s in test_samples]
        test_preds[sname] = tp
        test_overall[sname] = evaluate_5min_predictions(test_samples, tp, buckets)
        print(
            f"  {sname:<16} | VAL-CV(15m={cv_res['15m']['mae_skill']*100:+5.2f}%, 1h={cv_res['1h']['mae_skill']*100:+5.2f}%, 6h={cv_res['6h']['mae_skill']*100:+5.2f}%) | "
            f"TEST(15m={test_overall[sname]['15m']['mae']:.3f}/{test_overall[sname]['15m']['mae_skill']*100:+5.2f}%, "
            f"1h={test_overall[sname]['1h']['mae']:.3f}/{test_overall[sname]['1h']['mae_skill']*100:+5.2f}%, "
            f"6h={test_overall[sname]['6h']['mae']:.3f}/{test_overall[sname]['6h']['mae_skill']*100:+5.2f}%)",
            flush=True,
        )

    # 细粒度拆解（聚焦 ZS_5min_6h_raw, M6_raw, M6_v2_unc, M24_v2_unc）
    focus = ["ZS_5min_6h_raw", "M6_raw", "M6_v2_unc", "M24_v2_unc"]
    by_host = {}
    for h in sorted({s["host"] for s in test_samples}):
        idxs = [i for i, s in enumerate(test_samples) if s["host"] == h]
        hs = [test_samples[i] for i in idxs]
        by_host[h] = {
            "regime_counts": {r: sum(1 for s in hs if s["regime_3"] == r) for r in REGIME3_NAMES},
            "strategies": {
                k: evaluate_5min_predictions(hs, [test_preds[k][i] for i in idxs], CUM_BUCKETS_5M_6H)
                for k in focus
            },
        }

    by_regime3 = {}
    for rg in REGIME3_NAMES:
        idxs = [i for i, s in enumerate(test_samples) if s["regime_3"] == rg]
        rs = [test_samples[i] for i in idxs]
        by_regime3[rg] = {
            "n_samples": len(rs),
            "strategies": {
                k: evaluate_5min_predictions(rs, [test_preds[k][i] for i in idxs], CUM_BUCKETS_5M_6H)
                for k in focus
            },
        }

    dec_idxs = [i for i, s in enumerate(test_samples) if s["origin"] >= "2026-12-01"]
    dec_extrap = {
        "n_samples": len(dec_idxs),
        "strategies": {
            k: evaluate_5min_predictions([test_samples[i] for i in dec_idxs], [test_preds[k][i] for i in dec_idxs], CUM_BUCKETS_5M_6H)
            for k in focus
        },
    }

    by_shift = {}
    for label, uh in [("day_08BJT_00UTC", 0), ("night_20BJT_12UTC", 12)]:
        idxs = [i for i, s in enumerate(test_samples) if int(s["origin_hour_utc"]) == uh]
        by_shift[label] = {
            "n_samples": len(idxs),
            "strategies": {
                k: evaluate_5min_predictions([test_samples[i] for i in idxs], [test_preds[k][i] for i in idxs], CUM_BUCKETS_5M_6H)
                for k in focus
            },
        }

    sig_events = evaluate_significant_events(test_samples, {k: test_preds[k] for k in focus}, min_delta_mbar=5.0)

    pk_30m = None
    if args.cache_30m_dir is not None and args.cache_30m_dir.exists():
        pk_30m = cross_resolution_pk_with_30m(
            test_samples,
            {k: [p[:72] for p in test_preds[k]] for k in focus},
            args.cache_30m_dir,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "n_val_samples": len(val_samples),
        "n_test_samples": len(test_samples),
        "val_nested_loho_cv": val_cv,
        "fitted_policies": fitted_policies,
        "test_overall": test_overall,
        "test_by_host": by_host,
        "test_by_regime3": by_regime3,
        "test_dec_extrapolation": dec_extrap,
        "test_by_shift": by_shift,
        "significant_events_5mbar": sig_events,
        "cross_resolution_pk_30m": pk_30m,
    }
    out_p = args.output_dir / "fleet_5min_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    deploy_pol = {
        "version": "5min_v2",
        "target": "洁净室压力(mBar)",
        "M6_v2_unc": fitted_policies["M6_v2_unc"],
        "M24_v2_unc": fitted_policies["M24_v2_unc"],
    }
    (args.output_dir / "blend_policy_5min_v2.json").write_text(
        json.dumps(deploy_pol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"EVALUATE_5MIN_DONE report={out_p}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect")
    pc.add_argument("--zs-model", default="amazon/chronos-2")
    pc.add_argument("--model-6h", required=True)
    pc.add_argument("--model-24h", required=True)
    pc.add_argument("--data-dir", type=Path, required=True)
    pc.add_argument("--val-hosts", nargs="+", required=True)
    pc.add_argument("--test-hosts", nargs="+", required=True)
    pc.add_argument("--target", default="洁净室压力(mBar)")
    pc.add_argument("--segment-id", default="2026-11_12")
    pc.add_argument("--latest-origin", default="2026-12-11T00:00:00")
    pc.add_argument("--val-start-after", default="2026-12-03T00:00:00")
    pc.add_argument("--test-start-after", default="2026-11-04T00:00:00")
    pc.add_argument("--val-num-origins", type=int, default=20)
    pc.add_argument("--test-num-origins", type=int, default=80)
    pc.add_argument("--batch-size", type=int, default=64)
    pc.add_argument("--device", default="cuda")
    pc.add_argument("--local-files-only", action="store_true")
    pc.add_argument("--cache-dir", type=Path, required=True)

    pe = sub.add_parser("evaluate")
    pe.add_argument("--cache-dir", type=Path, required=True)
    pe.add_argument("--cache-30m-dir", type=Path, default=None)
    pe.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.cmd == "collect":
        return cmd_collect(args)
    if args.cmd == "evaluate":
        return cmd_evaluate(args)
    raise ValueError(f"Unknown cmd: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
