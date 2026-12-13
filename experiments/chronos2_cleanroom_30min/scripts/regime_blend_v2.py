#!/usr/bin/env python3
"""第二轮深化零成本“止血翻正”测试管线（严格零泄漏嵌套 LOHO-CV + 跨机台隔离盲测）。

两大子命令：
1. `collect`（GPU 一次性推理缓存）：
   - 对 Model_U_30min 与 Model_U_10min 在严格对齐的 12h 滚动起点上推理全套分位数
     `[0.1, 0.25, 0.5, 0.75, 0.9]` 与均值 `predictions`，严格右闭右标聚合到 30min 公共网格（96 步）。
   - 同时保留公共 30min 锚点 `p0_30m` 与实时 10min 锚点 `p0_10m` 及严格因果工况特征，
     打包为紧凑 `.npz + meta.json`，供本地秒级可复现消融分析。
2. `evaluate`（本地严格嵌套 LOHO-CV 拟合选型 + 一次性 5 台隔离外部盲测）：
   - 对比 `mean` vs `q50`（MAE 贝叶斯最优中位数）、V1 无约束策略、以及 V2 深化策略：
     * P1/P2: 逐 `(regime, seg)` 内层 LOHO-CV 门控 + 物理步长单调非增约束；
     * P3: 在 P1 基础上叠加 `q90 - q10` 不确定性衰减与残差软限幅（仅内层 CV 胜出时激活）；
     * P4: 10min + 30min 跨分辨率凸组合 + 内层 LOHO-CV 逐段门控 + 单调约束；
     * P5: P4 + 分位数不确定性门控与残差软限幅。
   - 双基准口径严格分离：
     * `anchor_30m`（统一 30min 公共基准 `p0_30m`，绝不借 10min 滞后差虚增 Skill）；
     * `anchor_10m`（严苛实时 10min 末点基准 `p0_10m`，检验相对最强实时 Persistence 的净收益）。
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
from regime_gated_blend import (  # noqa: E402
    CUM_BUCKETS_30M,
    SEGMENTS_30M,
    classify_regime,
)
from run_baseline import (  # noqa: E402
    assert_regular_grid,
    drop_observed_columns,
    iter_segments,
    last_valid_value,
)

QUANTILE_LEVELS = [0.1, 0.25, 0.5, 0.75, 0.9]
QUANTILE_KEYS = ["q10", "q25", "q50", "q75", "q90"]
PRED_FIELDS = ["mean", "q10", "q25", "q50", "q75", "q90"]
REGIME3_NAMES = ("idle", "active_steady", "active_trans")


def align_quantiles_to_30m_grid(
    pred_df: pd.DataFrame,
    future_df: pd.DataFrame,
    target: str,
    expected_len: int = 96,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """将原生分辨率的均值与多分位数预测及真值严格右闭右标聚合到 30min 公共网格。"""
    obs_col = observed_col_name(target)
    cols = ["timestamp", target] + ([obs_col] if obs_col in future_df.columns else [])
    actual = future_df[cols].copy().sort_values("timestamp").reset_index(drop=True)
    actual = actual.rename(columns={target: "y"})

    rename_map = {"predictions": "mean"}
    for q_val, q_key in zip(QUANTILE_LEVELS, QUANTILE_KEYS):
        col_name = str(q_val)
        if col_name in pred_df.columns:
            rename_map[col_name] = q_key
    keep_cols = ["timestamp"] + list(rename_map.keys())
    pred_sub = pred_df[keep_cols].rename(columns=rename_map)

    aligned = actual.merge(pred_sub, on="timestamp", how="left")
    if obs_col in aligned.columns:
        aligned["observed"] = aligned[obs_col].astype(bool)
    else:
        aligned["observed"] = aligned["y"].notna()
    aligned["y_obs"] = aligned["y"].where(aligned["observed"], np.nan)

    value_cols = ["y_obs"] + [c for c in PRED_FIELDS if c in aligned.columns]
    agg = aligned.set_index("timestamp")[value_cols].resample("30min", closed="right", label="right").mean()

    y_true = agg["y_obs"].to_numpy(dtype=np.float64)[:expected_len]
    preds: dict[str, np.ndarray] = {}
    valid = np.isfinite(y_true)
    for c in PRED_FIELDS:
        if c in agg.columns:
            arr = agg[c].to_numpy(dtype=np.float64)[:expected_len]
        else:
            arr = agg["mean"].to_numpy(dtype=np.float64)[:expected_len]
        preds[c] = arr
        valid = valid & np.isfinite(arr)
    return y_true, preds, valid


def compute_idle_streak_hours(context: pd.DataFrame, freq: pd.Timedelta) -> float:
    """严格因果地计算预测起点前连续停机小时数（仅基于输入上下文末端）。"""
    fan_on = context["风机运行"].to_numpy(dtype=np.float64) if "风机运行" in context.columns else np.ones(len(context))
    fan_hz = context["风频(Hz)"].to_numpy(dtype=np.float64) if "风频(Hz)" in context.columns else np.full(len(context), 50.0)
    is_idle = (np.nan_to_num(fan_on, nan=1.0) < 0.5) | (np.nan_to_num(fan_hz, nan=50.0) < 5.0)
    streak = 0
    for flag in is_idle[::-1]:
        if flag:
            streak += 1
        else:
            break
    return float(streak * freq.total_seconds() / 3600.0)


def collect_dual_predictions(
    pipe_30m,
    pipe_10m,
    data_dir: Path,
    hosts: list[str],
    target: str,
    segment_id: str,
    start_after: str,
    num_origins: int,
    batch_size: int,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """在完全对齐的 12h 滚动起点上一次性推理 Model_U_30min 与 Model_U_10min 并打包轨迹。"""
    start_after_ts = pd.Timestamp(start_after)
    if start_after_ts.tzinfo is not None:
        start_after_ts = start_after_ts.tz_convert("UTC").tz_localize(None)

    meta_rows: list[dict] = []
    arrays: dict[str, list[np.ndarray]] = {
        "y_true": [],
        "valid": [],
        **{f"m30_{k}": [] for k in PRED_FIELDS},
        **{f"m10_{k}": [] for k in PRED_FIELDS},
    }

    for host in hosts:
        p30 = data_dir / f"{host}_cross_family_17f_30min.parquet"
        p10 = data_dir / f"{host}_cross_family_17f_10min.parquet"
        df30 = pd.read_parquet(p30)
        df10 = pd.read_parquet(p10)
        df30["timestamp"] = pd.to_datetime(df30["timestamp"], utc=True).dt.tz_localize(None)
        df10["timestamp"] = pd.to_datetime(df10["timestamp"], utc=True).dt.tz_localize(None)

        seg30_map = dict(iter_segments(df30))
        seg10_map = dict(iter_segments(df10))
        if segment_id not in seg30_map or segment_id not in seg10_map:
            continue
        s30 = seg30_map[segment_id]
        s10 = seg10_map[segment_id]

        f30 = assert_regular_grid(s30["timestamp"])
        f10 = assert_regular_grid(s10["timestamp"])
        if f30 != pd.Timedelta("30min") or f10 != pd.Timedelta("10min"):
            raise ValueError(f"Unexpected freq for {host}: f30={f30}, f10={f10}")

        latest_30 = s30["timestamp"].max() - f30 * 96
        latest_10 = s10["timestamp"].max() - f10 * 288
        latest = min(latest_30, latest_10)
        origins = [latest - pd.Timedelta(hours=12) * i for i in range(num_origins)][::-1]

        host_added = 0
        for origin in origins:
            ctx30 = s30[s30["timestamp"] <= origin].tail(48).copy()
            fut30 = s30[s30["timestamp"] > origin].head(96).copy()
            ctx10 = s10[s10["timestamp"] <= origin].tail(144).copy()
            fut10 = s10[s10["timestamp"] > origin].head(288).copy()
            if len(ctx30) < 48 or len(fut30) < 96 or len(ctx10) < 144 or len(fut10) < 288:
                continue
            if ctx30["timestamp"].iloc[0] < start_after_ts or ctx10["timestamp"].iloc[0] < start_after_ts:
                continue

            p0_30m = last_valid_value(ctx30, target)
            p0_10m = last_valid_value(ctx10, target)
            if p0_30m is None or p0_10m is None:
                continue

            reg30 = classify_regime(ctx30, target, f30)
            reg10 = classify_regime(ctx10, target, f10)
            idle_streak_h = compute_idle_streak_hours(ctx30, f30)

            pred30_raw = pipe_30m.predict_df(
                drop_observed_columns(ctx30),
                prediction_length=96,
                quantile_levels=QUANTILE_LEVELS,
                id_column="item_id",
                timestamp_column="timestamp",
                target=[target],
                batch_size=batch_size,
            )
            pred30_raw["timestamp"] = pd.to_datetime(pred30_raw["timestamp"], utc=True).dt.tz_localize(None)
            pred30_t = pred30_raw[pred30_raw["target_name"] == target]
            y30, p30_dict, v30 = align_quantiles_to_30m_grid(pred30_t, fut30, target, expected_len=96)

            pred10_raw = pipe_10m.predict_df(
                drop_observed_columns(ctx10),
                prediction_length=288,
                quantile_levels=QUANTILE_LEVELS,
                id_column="item_id",
                timestamp_column="timestamp",
                target=[target],
                batch_size=batch_size,
            )
            pred10_raw["timestamp"] = pd.to_datetime(pred10_raw["timestamp"], utc=True).dt.tz_localize(None)
            pred10_t = pred10_raw[pred10_raw["target_name"] == target]
            y10, p10_dict, v10 = align_quantiles_to_30m_grid(pred10_t, fut10, target, expected_len=96)

            valid = v30 & v10
            if not valid.any():
                continue

            arrays["y_true"].append(y30.astype(np.float32))
            arrays["valid"].append(valid.astype(np.bool_))
            for k in PRED_FIELDS:
                arrays[f"m30_{k}"].append(p30_dict[k].astype(np.float32))
                arrays[f"m10_{k}"].append(p10_dict[k].astype(np.float32))

            meta_rows.append(
                {
                    "host": host,
                    "segment_id": segment_id,
                    "origin": origin.isoformat(),
                    "origin_hour_utc": int(origin.hour),
                    "p0_30m": float(p0_30m),
                    "p0_10m": float(p0_10m),
                    "regime_2": reg30["regime_2"],
                    "regime_3": reg30["regime_3"],
                    "regime_3_10m": reg10["regime_3"],
                    "fan_on_2h": reg30["fan_on_2h"],
                    "fan_hz_2h": reg30["fan_hz_2h"],
                    "ctx_std_6h": reg30["ctx_std_6h"],
                    "idle_streak_h": idle_streak_h,
                    "y_diff_10_vs_30_mae": float(np.nanmean(np.abs(y30[valid] - y10[valid]))),
                }
            )
            host_added += 1
        print(f"  collected {host}: +{host_added} (total={len(meta_rows)})", flush=True)

    packed = {k: np.stack(v, axis=0) for k, v in arrays.items()}
    return meta_rows, packed


def save_split_cache(out_dir: Path, split_name: str, meta_rows: list[dict], packed: dict[str, np.ndarray]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{split_name}_meta.json").write_text(
        json.dumps(meta_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez_compressed(out_dir / f"{split_name}_arrays.npz", **packed)


def load_split_cache(cache_dir: Path, split_name: str) -> list[dict]:
    """从离线缓存加载逐样本字典列表，供秒级严格嵌套 LOHO-CV 与盲测使用。"""
    meta_rows = json.loads((cache_dir / f"{split_name}_meta.json").read_text(encoding="utf-8"))
    npz = np.load(cache_dir / f"{split_name}_arrays.npz")
    samples = []
    for idx, meta in enumerate(meta_rows):
        rec = dict(meta)
        rec["y_true"] = npz["y_true"][idx].astype(np.float64)
        rec["valid"] = npz["valid"][idx].astype(bool)
        for prefix in ("m30", "m10"):
            for k in PRED_FIELDS:
                rec[f"{prefix}_{k}"] = npz[f"{prefix}_{k}"][idx].astype(np.float64)
        samples.append(rec)
    return samples


# ============================================================================
# 核心评估器与 V2 深化零成本门控融合算法（严格零泄漏）
# ============================================================================

def evaluate_predictions(
    samples: list[dict],
    preds_list: list[np.ndarray],
    baseline_key: str = "p0_30m",
) -> dict:
    """统一按 1h / 6h / 1d / 2d 累计桶计算 MAE、RMSE、Persistence MAE、Skill、胜率与中位数。"""
    report = {}
    for bname, end_idx in CUM_BUCKETS_30M:
        n_tot = 0
        ae_sum = 0.0
        base_ae_sum = 0.0
        se_sum = 0.0
        base_se_sum = 0.0
        skills = []
        wins = 0
        ties = 0
        for s, yhat_full in zip(samples, preds_list):
            m = s["valid"][:end_idx]
            if not m.any():
                continue
            y = s["y_true"][:end_idx][m]
            yhat = yhat_full[:end_idx][m]
            base = np.full_like(y, float(s[baseline_key]), dtype=np.float64)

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
                if o_mae < o_bmae - 1e-12:
                    wins += 1
                elif abs(o_mae - o_bmae) <= 1e-12:
                    ties += 1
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
            "ties": ties,
        }
    return report


def paired_comparison(
    samples: list[dict],
    preds_a: list[np.ndarray],
    preds_b: list[np.ndarray],
    bucket_end: int,
) -> dict:
    """计算策略 A 相对策略 B 在指定桶的逐起点配对胜负与 MAE 差。"""
    wins_a = 0
    wins_b = 0
    ties = 0
    ae_a = 0.0
    ae_b = 0.0
    n_tot = 0
    for s, pa, pb in zip(samples, preds_a, preds_b):
        m = s["valid"][:bucket_end]
        if not m.any():
            continue
        y = s["y_true"][:bucket_end][m]
        ea = float(np.abs(pa[:bucket_end][m] - y).sum())
        eb = float(np.abs(pb[:bucket_end][m] - y).sum())
        ae_a += ea
        ae_b += eb
        n_tot += len(y)
        if ea < eb - 1e-12:
            wins_a += 1
        elif eb < ea - 1e-12:
            wins_b += 1
        else:
            ties += 1
    return {
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "mae_a": ae_a / max(n_tot, 1),
        "mae_b": ae_b / max(n_tot, 1),
        "mae_gain": (ae_b - ae_a) / max(n_tot, 1),
    }


def _collect_segment_arrays(
    samples: list[dict],
    seg_a: int,
    seg_b: int,
    pred_key: str,
    anchor_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    y_l, p_l, a_l = [], [], []
    for s in samples:
        m = s["valid"][seg_a:seg_b]
        if not m.any():
            continue
        y_l.append(s["y_true"][seg_a:seg_b][m])
        p_l.append(s[pred_key][seg_a:seg_b][m])
        a_l.append(np.full(int(m.sum()), float(s[anchor_key]), dtype=np.float64))
    if not y_l:
        return None
    return np.concatenate(y_l), np.concatenate(p_l), np.concatenate(a_l)


def _search_best_w_1d(
    y: np.ndarray,
    p: np.ndarray,
    a: np.ndarray,
    w_max: float = 1.0,
    grid_step: float = 0.02,
) -> tuple[float, float]:
    """在 [0, w_max] 网格搜索最小化 MAE 的线性收缩权重。"""
    grid = np.round(np.arange(0.0, w_max + 1e-9, grid_step), 4)
    if len(grid) == 0:
        return 0.0, float(np.mean(np.abs(y - a)))
    # 向量化评估所有候选 w
    preds = a[None, :] + grid[:, None] * (p - a)[None, :]
    maes = np.mean(np.abs(y[None, :] - preds), axis=1)
    best_idx = int(np.argmin(maes))
    # 若与 w=0 持平则优先取 0（保守原则）
    if maes[best_idx] >= maes[0] - 1e-12:
        return 0.0, float(maes[0])
    return float(grid[best_idx]), float(maes[best_idx])


def _enforce_monotonic_caps(w_map: dict[str, float], regime_name: str) -> dict[str, float]:
    """施加物理单调非增约束，防止远期步长权重反弹过拟合。

    - `idle` 与 `active_trans`：严格满足 `w(0_1h) >= w(1_6h) >= w(6_24h) >= w(24_48h)`；
    - `active_steady`：`0_1h` 与 `1_6h` 允许各自独立（稳态打印中期信号可高于首小时噪声），
      但远期 `6_24h <= 1_6h` 且 `24_48h <= 6_24h`。
    """
    out = dict(w_map)
    if regime_name == "active_steady":
        out["6_24h"] = min(out["6_24h"], out["1_6h"])
        out["24_48h"] = min(out["24_48h"], out["6_24h"])
    else:
        out["1_6h"] = min(out["1_6h"], out["0_1h"])
        out["6_24h"] = min(out["6_24h"], out["1_6h"])
        out["24_48h"] = min(out["24_48h"], out["6_24h"])
    return out


def fit_single_model_policy(
    samples: list[dict],
    pred_key: str,
    anchor_key: str,
    regime_key: str | None,
    cv_gated: bool = False,
    monotonic: bool = False,
    min_cv_skill_margin: float = 0.001,
    min_host_win_frac: float = 0.5,
    grid_step: float = 0.02,
) -> dict:
    """拟合单模型分段收缩策略，支持内层 LOHO-CV 逐段门控与物理单调非增约束。"""
    groups = {"global": samples} if regime_key is None else {
        r: [s for s in samples if s[regime_key] == r] for r in REGIME3_NAMES
    }

    weights: dict[str, dict[str, float]] = {}
    diagnostics: dict[str, dict[str, dict]] = {}

    for gname, gsamples in groups.items():
        weights[gname] = {}
        diagnostics[gname] = {}
        hosts = sorted({s["host"] for s in gsamples})

        for seg_name, a, b in SEGMENTS_30M:
            arr = _collect_segment_arrays(gsamples, a, b, pred_key, anchor_key)
            if arr is None:
                weights[gname][seg_name] = 0.0
                diagnostics[gname][seg_name] = {"n_samples": 0, "kept": False, "reason": "empty"}
                continue

            # 如果启用了单调约束，按前序段权重限制当前段搜索上界
            w_upper = 1.0
            if monotonic:
                if gname == "active_steady":
                    if seg_name == "6_24h":
                        w_upper = weights[gname]["1_6h"]
                    elif seg_name == "24_48h":
                        w_upper = weights[gname]["6_24h"]
                else:
                    if seg_name == "1_6h":
                        w_upper = weights[gname]["0_1h"]
                    elif seg_name == "6_24h":
                        w_upper = weights[gname]["1_6h"]
                    elif seg_name == "24_48h":
                        w_upper = weights[gname]["6_24h"]

            if w_upper <= 1e-9:
                weights[gname][seg_name] = 0.0
                diagnostics[gname][seg_name] = {"n_samples": len(gsamples), "kept": False, "reason": "monotonic_cap_zero"}
                continue

            w_full, mae_in = _search_best_w_1d(arr[0], arr[1], arr[2], w_max=w_upper, grid_step=grid_step)
            if not cv_gated or w_full <= 1e-9 or len(hosts) < 3:
                weights[gname][seg_name] = w_full
                diagnostics[gname][seg_name] = {"n_samples": len(gsamples), "w_raw": w_full, "kept": w_full > 0}
                continue

            # 内层 LOHO-CV 检验该 (regime, seg) 是否具备真实跨机台正收益
            oof_ae = 0.0
            base_ae = 0.0
            host_wins = 0
            host_evals = 0
            for held in hosts:
                tr_g = [s for s in gsamples if s["host"] != held]
                va_g = [s for s in gsamples if s["host"] == held]
                tr_arr = _collect_segment_arrays(tr_g, a, b, pred_key, anchor_key)
                va_arr = _collect_segment_arrays(va_g, a, b, pred_key, anchor_key)
                if tr_arr is None or va_arr is None:
                    continue
                w_fold, _ = _search_best_w_1d(tr_arr[0], tr_arr[1], tr_arr[2], w_max=w_upper, grid_step=grid_step)
                pred_va = va_arr[2] + w_fold * (va_arr[1] - va_arr[2])
                e_m = float(np.abs(va_arr[0] - pred_va).sum())
                e_b = float(np.abs(va_arr[0] - va_arr[2]).sum())
                oof_ae += e_m
                base_ae += e_b
                if e_b > 0:
                    host_evals += 1
                    if e_m < e_b - 1e-12:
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

        if monotonic:
            weights[gname] = _enforce_monotonic_caps(weights[gname], gname)

    return {
        "type": "single",
        "pred_key": pred_key,
        "anchor_key": anchor_key,
        "regime_key": regime_key,
        "weights": weights,
        "uncertainty": {"alpha": 0.0, "cap": None, "iqr_ref": 10.0, "prefix": pred_key.split("_")[0]},
        "diagnostics": diagnostics,
    }


def apply_single_policy_to_sample(sample: dict, policy: dict) -> np.ndarray:
    """应用单模型分段收缩策略（含可选的 q90-q10 不确定性衰减与残差软限幅）。"""
    rkey = policy["regime_key"]
    gname = "global" if rkey is None else sample[rkey]
    w_map = policy["weights"].get(gname) or policy["weights"].get("global")
    p0 = float(sample[policy["anchor_key"]])
    yhat_raw = sample[policy["pred_key"]]
    delta = yhat_raw - p0

    unc = policy.get("uncertainty", {})
    alpha = float(unc.get("alpha", 0.0))
    cap = unc.get("cap")
    iqr_ref = float(unc.get("iqr_ref", 10.0))
    prefix = unc.get("prefix", policy["pred_key"].split("_")[0])

    if alpha > 0.0:
        iqr = np.maximum(sample[f"{prefix}_q90"] - sample[f"{prefix}_q10"], 0.0)
        conf = 1.0 / (1.0 + alpha * (iqr / max(iqr_ref, 1e-6)) ** 2)
    else:
        conf = np.ones_like(delta)

    if cap is not None and float(cap) > 0.0:
        cap_f = float(cap)
        delta_eff = cap_f * np.tanh(delta / cap_f)
    else:
        delta_eff = delta

    out = np.full_like(yhat_raw, p0, dtype=np.float64)
    for seg_name, a, b in SEGMENTS_30M:
        w = float(w_map[seg_name]) if w_map else 1.0
        out[a:b] = p0 + w * conf[a:b] * delta_eff[a:b]
    return out


def fit_uncertainty_params_for_single(
    samples: list[dict],
    base_policy: dict,
    anchor_key: str,
) -> dict:
    """在单模型基础策略之上，用内层 LOHO-CV 选择 q90-q10 不确定性衰减与软限幅参数。

    严格原则：只有当内层 LOHO-CV 同时改善 6h MAE 且不恶化 2d MAE 时，才激活非零 alpha 或有限 cap，
    否则自动退化回 alpha=0, cap=None（零过拟合）。
    """
    prefix = base_policy["pred_key"].split("_")[0]
    iqr_vals = []
    for s in samples:
        m = s["valid"]
        if m.any():
            iqr_vals.append(np.maximum(s[f"{prefix}_q90"][m] - s[f"{prefix}_q10"][m], 0.0))
    iqr_ref = float(np.median(np.concatenate(iqr_vals))) if iqr_vals else 10.0
    iqr_ref = max(iqr_ref, 1.0)

    # 仅在有效权重 > 0 的分段上评估不确定性调制
    alpha_grid = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    cap_grid: list[float | None] = [None, 30.0, 20.0, 15.0, 10.0, 6.0]

    hosts = sorted({s["host"] for s in samples})
    if len(hosts) < 3:
        pol = json.loads(json.dumps(base_policy))
        pol["uncertainty"] = {"alpha": 0.0, "cap": None, "iqr_ref": iqr_ref, "prefix": prefix}
        return pol

    # 预先构建每折基础权重（沿用 base_policy 内层门控掩码，仅对通过门控的分段重拟合权重，消除冗余第三层嵌套）
    kept_mask = {
        g: {seg: (w > 1e-9) for seg, w in segs.items()}
        for g, segs in base_policy["weights"].items()
    }
    fold_base_policies: dict[str, dict] = {}
    for held in hosts:
        tr = [s for s in samples if s["host"] != held]
        fp = fit_single_model_policy(
            tr,
            pred_key=base_policy["pred_key"],
            anchor_key=anchor_key,
            regime_key=base_policy["regime_key"],
            cv_gated=False,
            monotonic=True,
        )
        for g, segs in fp["weights"].items():
            for seg in segs:
                if not kept_mask.get(g, {}).get(seg, False):
                    segs[seg] = 0.0
        fold_base_policies[held] = fp

    best_cfg = (0.0, None)
    best_score = None
    baseline_2d = None
    baseline_6h = None

    for alpha in alpha_grid:
        for cap in cap_grid:
            oof_preds = []
            for s in samples:
                fp = dict(fold_base_policies[s["host"]])
                fp["uncertainty"] = {"alpha": alpha, "cap": cap, "iqr_ref": iqr_ref, "prefix": prefix}
                oof_preds.append(apply_single_policy_to_sample(s, fp))
            ev = evaluate_predictions(samples, oof_preds, baseline_key=anchor_key)
            m6 = ev["6h"]["mae"]
            m2 = ev["2d"]["mae"]
            if alpha == 0.0 and cap is None:
                baseline_6h = m6
                baseline_2d = m2
                best_score = (m2, m6)
                continue
            # 只有当 2d 不劣化（<= baseline_2d + 1e-4）且 (2d, 6h) 严格更优才采纳
            if baseline_2d is not None and m2 <= baseline_2d + 1e-4:
                if (m2 < baseline_2d - 5e-4) or (m6 < baseline_6h - 5e-3):
                    cand_score = (m2, m6)
                    if best_score is None or cand_score < best_score:
                        best_score = cand_score
                        best_cfg = (alpha, cap)

    pol = json.loads(json.dumps(base_policy))
    pol["uncertainty"] = {
        "alpha": best_cfg[0],
        "cap": best_cfg[1],
        "iqr_ref": iqr_ref,
        "prefix": prefix,
        "cv_baseline_6h": baseline_6h,
        "cv_baseline_2d": baseline_2d,
        "cv_best_2d": best_score[0] if best_score else None,
        "cv_best_6h": best_score[1] if best_score else None,
    }
    return pol


def _build_simplex_grid(step: float = 0.05, sum_max: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """生成二维凸单纯形网格 {(w10, w30): w10>=0, w30>=0, w10+w30<=sum_max}。"""
    vals = np.round(np.arange(0.0, sum_max + 1e-9, step), 4)
    w10_list, w30_list = [], []
    for w10 in vals:
        for w30 in vals:
            if w10 + w30 <= sum_max + 1e-9:
                w10_list.append(w10)
                w30_list.append(w30)
    return np.asarray(w10_list, dtype=np.float64), np.asarray(w30_list, dtype=np.float64)


def _search_best_dual_weights(
    y: np.ndarray,
    p10: np.ndarray,
    p30: np.ndarray,
    a: np.ndarray,
    sum_max: float = 1.0,
    step: float = 0.05,
) -> tuple[float, float, float]:
    """在凸单纯形上搜索最小化 MAE 的 (w10, w30)。"""
    w10_g, w30_g = _build_simplex_grid(step=step, sum_max=sum_max)
    if len(w10_g) == 0:
        return 0.0, 0.0, float(np.mean(np.abs(y - a)))
    d10 = p10 - a
    d30 = p30 - a
    preds = a[None, :] + w10_g[:, None] * d10[None, :] + w30_g[:, None] * d30[None, :]
    maes = np.mean(np.abs(y[None, :] - preds), axis=1)
    best_idx = int(np.argmin(maes))
    if maes[best_idx] >= maes[0] - 1e-12:
        return 0.0, 0.0, float(maes[0])
    return float(w10_g[best_idx]), float(w30_g[best_idx]), float(maes[best_idx])


def _collect_dual_segment_arrays(
    samples: list[dict],
    seg_a: int,
    seg_b: int,
    key_10m: str,
    key_30m: str,
    anchor_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    y_l, p10_l, p30_l, a_l = [], [], [], []
    for s in samples:
        m = s["valid"][seg_a:seg_b]
        if not m.any():
            continue
        y_l.append(s["y_true"][seg_a:seg_b][m])
        p10_l.append(s[key_10m][seg_a:seg_b][m])
        p30_l.append(s[key_30m][seg_a:seg_b][m])
        a_l.append(np.full(int(m.sum()), float(s[anchor_key]), dtype=np.float64))
    if not y_l:
        return None
    return (
        np.concatenate(y_l),
        np.concatenate(p10_l),
        np.concatenate(p30_l),
        np.concatenate(a_l),
    )


def fit_dual_res_policy(
    samples: list[dict],
    key_10m: str,
    key_30m: str,
    anchor_key: str,
    regime_key: str | None = "regime_3",
    cv_gated: bool = True,
    monotonic: bool = True,
    min_cv_skill_margin: float = 0.001,
    min_host_win_frac: float = 0.5,
    step: float = 0.05,
) -> dict:
    """拟合 10min + 30min 跨分辨率双塔凸组合策略（含内层 LOHO-CV 逐段门控与单调约束）。"""
    groups = {"global": samples} if regime_key is None else {
        r: [s for s in samples if s[regime_key] == r] for r in REGIME3_NAMES
    }

    weights: dict[str, dict[str, list[float]]] = {}
    diagnostics: dict[str, dict[str, dict]] = {}

    for gname, gsamples in groups.items():
        weights[gname] = {}
        diagnostics[gname] = {}
        hosts = sorted({s["host"] for s in gsamples})

        for seg_name, a, b in SEGMENTS_30M:
            arr = _collect_dual_segment_arrays(gsamples, a, b, key_10m, key_30m, anchor_key)
            if arr is None:
                weights[gname][seg_name] = [0.0, 0.0]
                diagnostics[gname][seg_name] = {"n_samples": 0, "kept": False}
                continue

            sum_upper = 1.0
            if monotonic:
                if gname == "active_steady":
                    if seg_name == "6_24h":
                        sum_upper = sum(weights[gname]["1_6h"])
                    elif seg_name == "24_48h":
                        sum_upper = sum(weights[gname]["6_24h"])
                else:
                    if seg_name == "1_6h":
                        sum_upper = sum(weights[gname]["0_1h"])
                    elif seg_name == "6_24h":
                        sum_upper = sum(weights[gname]["1_6h"])
                    elif seg_name == "24_48h":
                        sum_upper = sum(weights[gname]["6_24h"])

            if sum_upper <= 1e-9:
                weights[gname][seg_name] = [0.0, 0.0]
                diagnostics[gname][seg_name] = {"n_samples": len(gsamples), "kept": False, "reason": "monotonic_cap_zero"}
                continue

            w10, w30, _ = _search_best_dual_weights(arr[0], arr[1], arr[2], arr[3], sum_max=sum_upper, step=step)
            if not cv_gated or (w10 + w30) <= 1e-9 or len(hosts) < 3:
                weights[gname][seg_name] = [w10, w30]
                diagnostics[gname][seg_name] = {"n_samples": len(gsamples), "w_raw": [w10, w30], "kept": (w10 + w30) > 0}
                continue

            oof_ae = 0.0
            base_ae = 0.0
            host_wins = 0
            host_evals = 0
            for held in hosts:
                tr_g = [s for s in gsamples if s["host"] != held]
                va_g = [s for s in gsamples if s["host"] == held]
                tr_arr = _collect_dual_segment_arrays(tr_g, a, b, key_10m, key_30m, anchor_key)
                va_arr = _collect_dual_segment_arrays(va_g, a, b, key_10m, key_30m, anchor_key)
                if tr_arr is None or va_arr is None:
                    continue
                wf10, wf30, _ = _search_best_dual_weights(
                    tr_arr[0], tr_arr[1], tr_arr[2], tr_arr[3], sum_max=sum_upper, step=step
                )
                pred_va = va_arr[3] + wf10 * (va_arr[1] - va_arr[3]) + wf30 * (va_arr[2] - va_arr[3])
                e_m = float(np.abs(va_arr[0] - pred_va).sum())
                e_b = float(np.abs(va_arr[0] - va_arr[3]).sum())
                oof_ae += e_m
                base_ae += e_b
                if e_b > 0:
                    host_evals += 1
                    if e_m < e_b - 1e-12:
                        host_wins += 1

            cv_skill = 1.0 - oof_ae / base_ae if base_ae > 0 else -1.0
            win_frac = host_wins / max(host_evals, 1)
            passed = (cv_skill >= min_cv_skill_margin) and (win_frac >= min_host_win_frac)
            weights[gname][seg_name] = [w10, w30] if passed else [0.0, 0.0]
            diagnostics[gname][seg_name] = {
                "n_samples": len(gsamples),
                "n_hosts": host_evals,
                "w_raw": [w10, w30],
                "cv_skill": cv_skill,
                "host_win_frac": win_frac,
                "kept": passed,
            }

    return {
        "type": "dual",
        "key_10m": key_10m,
        "key_30m": key_30m,
        "anchor_key": anchor_key,
        "regime_key": regime_key,
        "weights": weights,
        "uncertainty": {"alpha": 0.0, "cap": None, "iqr_ref": 10.0},
        "diagnostics": diagnostics,
    }


def apply_dual_policy_to_sample(sample: dict, policy: dict) -> np.ndarray:
    """应用 10min + 30min 跨分辨率双塔凸组合策略（含可选不确定性衰减与残差软限幅）。"""
    rkey = policy["regime_key"]
    gname = "global" if rkey is None else sample[rkey]
    w_map = policy["weights"].get(gname) or policy["weights"].get("global")
    p0 = float(sample[policy["anchor_key"]])
    d10 = sample[policy["key_10m"]] - p0
    d30 = sample[policy["key_30m"]] - p0

    unc = policy.get("uncertainty", {})
    alpha = float(unc.get("alpha", 0.0))
    cap = unc.get("cap")
    iqr_ref = float(unc.get("iqr_ref", 10.0))

    if alpha > 0.0:
        iqr10 = np.maximum(sample["m10_q90"] - sample["m10_q10"], 0.0)
        iqr30 = np.maximum(sample["m30_q90"] - sample["m30_q10"], 0.0)
        conf10 = 1.0 / (1.0 + alpha * (iqr10 / max(iqr_ref, 1e-6)) ** 2)
        conf30 = 1.0 / (1.0 + alpha * (iqr30 / max(iqr_ref, 1e-6)) ** 2)
    else:
        conf10 = np.ones_like(d10)
        conf30 = np.ones_like(d30)

    out = np.full_like(d30, p0, dtype=np.float64)
    for seg_name, a, b in SEGMENTS_30M:
        w10, w30 = w_map[seg_name] if w_map else (0.0, 1.0)
        delta_seg = w10 * conf10[a:b] * d10[a:b] + w30 * conf30[a:b] * d30[a:b]
        if cap is not None and float(cap) > 0.0:
            cap_f = float(cap)
            delta_seg = cap_f * np.tanh(delta_seg / cap_f)
        out[a:b] = p0 + delta_seg
    return out


def fit_uncertainty_params_for_dual(
    samples: list[dict],
    base_policy: dict,
    anchor_key: str,
) -> dict:
    """在双塔基础策略之上，用内层 LOHO-CV 搜索不确定性衰减与残差软限幅。"""
    iqr_vals = []
    for s in samples:
        m = s["valid"]
        if m.any():
            iqr_vals.append(
                0.5 * (
                    np.maximum(s["m10_q90"][m] - s["m10_q10"][m], 0.0)
                    + np.maximum(s["m30_q90"][m] - s["m30_q10"][m], 0.0)
                )
            )
    iqr_ref = float(np.median(np.concatenate(iqr_vals))) if iqr_vals else 10.0
    iqr_ref = max(iqr_ref, 1.0)

    alpha_grid = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    cap_grid: list[float | None] = [None, 30.0, 20.0, 15.0, 10.0, 6.0]
    hosts = sorted({s["host"] for s in samples})
    if len(hosts) < 3:
        pol = json.loads(json.dumps(base_policy))
        pol["uncertainty"] = {"alpha": 0.0, "cap": None, "iqr_ref": iqr_ref}
        return pol

    kept_mask = {
        g: {seg: (sum(w) > 1e-9) for seg, w in segs.items()}
        for g, segs in base_policy["weights"].items()
    }
    fold_base_policies = {}
    for held in hosts:
        tr = [s for s in samples if s["host"] != held]
        fp = fit_dual_res_policy(
            tr,
            key_10m=base_policy["key_10m"],
            key_30m=base_policy["key_30m"],
            anchor_key=anchor_key,
            regime_key=base_policy["regime_key"],
            cv_gated=False,
            monotonic=True,
        )
        for g, segs in fp["weights"].items():
            for seg in segs:
                if not kept_mask.get(g, {}).get(seg, False):
                    segs[seg] = [0.0, 0.0]
        fold_base_policies[held] = fp

    best_cfg = (0.0, None)
    best_score = None
    baseline_6h = None
    baseline_2d = None
    for alpha in alpha_grid:
        for cap in cap_grid:
            oof_preds = []
            for s in samples:
                fp = dict(fold_base_policies[s["host"]])
                fp["uncertainty"] = {"alpha": alpha, "cap": cap, "iqr_ref": iqr_ref}
                oof_preds.append(apply_dual_policy_to_sample(s, fp))
            ev = evaluate_predictions(samples, oof_preds, baseline_key=anchor_key)
            m6, m2 = ev["6h"]["mae"], ev["2d"]["mae"]
            if alpha == 0.0 and cap is None:
                baseline_6h, baseline_2d = m6, m2
                best_score = (m2, m6)
                continue
            if baseline_2d is not None and m2 <= baseline_2d + 1e-4:
                if (m2 < baseline_2d - 5e-4) or (m6 < baseline_6h - 5e-3):
                    cand_score = (m2, m6)
                    if best_score is None or cand_score < best_score:
                        best_score = cand_score
                        best_cfg = (alpha, cap)

    pol = json.loads(json.dumps(base_policy))
    pol["uncertainty"] = {
        "alpha": best_cfg[0],
        "cap": best_cfg[1],
        "iqr_ref": iqr_ref,
        "cv_baseline_6h": baseline_6h,
        "cv_baseline_2d": baseline_2d,
        "cv_best_2d": best_score[0] if best_score else None,
        "cv_best_6h": best_score[1] if best_score else None,
    }
    return pol


def apply_policy(samples: list[dict], policy: dict) -> list[np.ndarray]:
    if policy["type"] == "raw":
        key = policy["pred_key"]
        return [s[key].copy() for s in samples]
    if policy["type"] == "single":
        return [apply_single_policy_to_sample(s, policy) for s in samples]
    if policy["type"] == "dual":
        return [apply_dual_policy_to_sample(s, policy) for s in samples]
    raise ValueError(f"Unknown policy type: {policy['type']}")


def run_nested_loho_cv(
    val_samples: list[dict],
    fit_fn,
    baseline_key: str,
) -> tuple[dict, list[np.ndarray]]:
    """严格外层嵌套 LOHO-CV：留出 1 台训练机，其余 16 台独立执行完整 fit_fn（含内层 CV 门控与超参）。"""
    hosts = sorted({s["host"] for s in val_samples})
    oof_preds: list[np.ndarray | None] = [None] * len(val_samples)
    for held in hosts:
        tr = [s for s in val_samples if s["host"] != held]
        pol = fit_fn(tr)
        for idx, s in enumerate(val_samples):
            if s["host"] == held:
                oof_preds[idx] = apply_policy([s], pol)[0]
    preds_checked = [p for p in oof_preds if p is not None]
    return evaluate_predictions(val_samples, preds_checked, baseline_key=baseline_key), preds_checked


def run_anchor_suite(
    val_samples: list[dict],
    test_samples: list[dict],
    anchor_key: str,
    baseline_key: str,
) -> dict:
    """在指定锚点与评估基准口径下，完成全部候选策略的嵌套 LOHO-CV 选型与一次性隔离盲测。"""
    strategy_fitters = {
        # 原始模型对照：mean vs q50
        "B0_m30_mean_raw": lambda tr: {"type": "raw", "pred_key": "m30_mean"},
        "B1_m30_q50_raw": lambda tr: {"type": "raw", "pred_key": "m30_q50"},
        "B2_m10_mean_raw": lambda tr: {"type": "raw", "pred_key": "m10_mean"},
        "B3_m10_q50_raw": lambda tr: {"type": "raw", "pred_key": "m10_q50"},
        # V1 无约束基线复现
        "V1_m30_S1_global": lambda tr: fit_single_model_policy(
            tr, "m30_mean", anchor_key, regime_key=None, cv_gated=False, monotonic=False
        ),
        "V1_m30_S3_regime3": lambda tr: fit_single_model_policy(
            tr, "m30_mean", anchor_key, regime_key="regime_3", cv_gated=False, monotonic=False
        ),
        # V2-A: 单模型 LOHO-CV 逐段门控 + 物理单调约束（mean & q50 对照）
        "V2_m30_mean_cvmono": lambda tr: fit_single_model_policy(
            tr, "m30_mean", anchor_key, regime_key="regime_3", cv_gated=True, monotonic=True
        ),
        "V2_m30_q50_cvmono": lambda tr: fit_single_model_policy(
            tr, "m30_q50", anchor_key, regime_key="regime_3", cv_gated=True, monotonic=True
        ),
        "V2_m10_mean_cvmono": lambda tr: fit_single_model_policy(
            tr, "m10_mean", anchor_key, regime_key="regime_3", cv_gated=True, monotonic=True
        ),
        "V2_m10_q50_cvmono": lambda tr: fit_single_model_policy(
            tr, "m10_q50", anchor_key, regime_key="regime_3", cv_gated=True, monotonic=True
        ),
        # V2-B: 叠加 q90-q10 不确定性衰减 + 残差软限幅
        "V2_m30_q50_unc": lambda tr: fit_uncertainty_params_for_single(
            tr,
            fit_single_model_policy(
                tr, "m30_q50", anchor_key, regime_key="regime_3", cv_gated=True, monotonic=True
            ),
            anchor_key=anchor_key,
        ),
        # V2-C: 10min + 30min 跨分辨率双塔凸组合 + LOHO-CV 门控 + 单调约束（mean & q50）
        "V2_dual_mean_cvmono": lambda tr: fit_dual_res_policy(
            tr, "m10_mean", "m30_mean", anchor_key, regime_key="regime_3", cv_gated=True, monotonic=True
        ),
        "V2_dual_q50_cvmono": lambda tr: fit_dual_res_policy(
            tr, "m10_q50", "m30_q50", anchor_key, regime_key="regime_3", cv_gated=True, monotonic=True
        ),
        # V2-D: 双塔 q50 + 不确定性门控与软限幅
        "V2_dual_q50_unc": lambda tr: fit_uncertainty_params_for_dual(
            tr,
            fit_dual_res_policy(
                tr, "m10_q50", "m30_q50", anchor_key, regime_key="regime_3", cv_gated=True, monotonic=True
            ),
            anchor_key=anchor_key,
        ),
    }

    val_nested_cv = {}
    fitted_policies = {}
    test_overall = {}
    test_preds_map: dict[str, list[np.ndarray]] = {}

    for sname, fit_fn in strategy_fitters.items():
        cv_eval, _ = run_nested_loho_cv(val_samples, fit_fn, baseline_key=baseline_key)
        val_nested_cv[sname] = cv_eval
        pol = fit_fn(val_samples)
        fitted_policies[sname] = pol
        t_preds = apply_policy(test_samples, pol)
        test_preds_map[sname] = t_preds
        test_overall[sname] = evaluate_predictions(test_samples, t_preds, baseline_key=baseline_key)
        print(
            f"  [{anchor_key}] {sname:<22} | "
            f"VAL-CV(1h={cv_eval['1h']['mae_skill']*100:+5.2f}%, 6h={cv_eval['6h']['mae_skill']*100:+5.2f}%, 2d={cv_eval['2d']['mae_skill']*100:+5.2f}%) | "
            f"TEST(1h={test_overall[sname]['1h']['mae']:.3f}/{test_overall[sname]['1h']['mae_skill']*100:+5.2f}%, "
            f"6h={test_overall[sname]['6h']['mae']:.3f}/{test_overall[sname]['6h']['mae_skill']*100:+5.2f}%, "
            f"2d={test_overall[sname]['2d']['mae']:.3f}/{test_overall[sname]['2d']['mae_skill']*100:+5.2f}%)",
            flush=True,
        )

    # 严格仅按训练机外层嵌套 LOHO-CV 锁定主策略（绝不触碰测试机！）
    v2_candidates = [k for k in strategy_fitters if k.startswith("V2_")]
    primary_2d = min(v2_candidates, key=lambda k: val_nested_cv[k]["2d"]["mae"])
    # 止血约束下的 0–6h 最优策略：要求外层 LOHO-CV 2d >= -0.05%（零失血），再选 6h MAE 最小
    safe_candidates = [
        k for k in v2_candidates if (val_nested_cv[k]["2d"]["mae_skill"] or -1.0) >= -0.0005
    ] or v2_candidates
    primary_6h_safe = min(safe_candidates, key=lambda k: val_nested_cv[k]["6h"]["mae"])

    # 细粒度盲测拆解（基于锁定主策略与 V1_S1 / raw 对照）
    focus_names = list(dict.fromkeys([
        "B0_m30_mean_raw", "B1_m30_q50_raw", "B3_m10_q50_raw",
        "V1_m30_S1_global", "V1_m30_S3_regime3", primary_2d, primary_6h_safe,
    ]))

    # 1. 按 5 台隔离测试机拆解
    by_host = {}
    for h in sorted({s["host"] for s in test_samples}):
        idxs = [i for i, s in enumerate(test_samples) if s["host"] == h]
        hs = [test_samples[i] for i in idxs]
        by_host[h] = {
            "regime_counts": {r: sum(1 for s in hs if s["regime_3"] == r) for r in REGIME3_NAMES},
            "strategies": {
                n: evaluate_predictions(hs, [test_preds_map[n][i] for i in idxs], baseline_key=baseline_key)
                for n in focus_names
            },
        }

    # 2. 按三态工况拆解
    by_regime3 = {}
    for r in REGIME3_NAMES:
        idxs = [i for i, s in enumerate(test_samples) if s["regime_3"] == r]
        rs = [test_samples[i] for i in idxs]
        by_regime3[r] = {
            "n_samples": len(rs),
            "strategies": {
                n: evaluate_predictions(rs, [test_preds_map[n][i] for i in idxs], baseline_key=baseline_key)
                for n in focus_names
            },
        }

    # 3. 2026-12 全新时间外推子集拆解（origin >= 2026-12-01）
    dec_idxs = [i for i, s in enumerate(test_samples) if s["origin"] >= "2026-12-01"]
    dec_samples = [test_samples[i] for i in dec_idxs]
    dec_extrap = {
        "n_samples": len(dec_samples),
        "strategies": {
            n: evaluate_predictions(dec_samples, [test_preds_map[n][i] for i in dec_idxs], baseline_key=baseline_key)
            for n in focus_names
        },
    }

    # 4. 白班换型高峰（00:00 UTC = 08:00 BJT）vs 晚间稳态（12:00 UTC = 20:00 BJT）
    by_shift = {}
    for label, utc_h in [("day_08BJT_00UTC", 0), ("night_20BJT_12UTC", 12)]:
        idxs = [i for i, s in enumerate(test_samples) if int(s["origin_hour_utc"]) == utc_h]
        ss = [test_samples[i] for i in idxs]
        by_shift[label] = {
            "n_samples": len(ss),
            "strategies": {
                n: evaluate_predictions(ss, [test_preds_map[n][i] for i in idxs], baseline_key=baseline_key)
                for n in focus_names
            },
        }

    # 5. 配对胜负检验
    paired = {}
    for ref in ("B0_m30_mean_raw", "V1_m30_S1_global", "V1_m30_S3_regime3"):
        paired[f"{primary_6h_safe}_vs_{ref}"] = {
            bname: paired_comparison(test_samples, test_preds_map[primary_6h_safe], test_preds_map[ref], end_idx)
            for bname, end_idx in CUM_BUCKETS_30M
        }

    return {
        "anchor_key": anchor_key,
        "baseline_key": baseline_key,
        "selected_primary_2d": primary_2d,
        "selected_primary_6h_safe": primary_6h_safe,
        "val_nested_loho_cv": val_nested_cv,
        "fitted_policies": fitted_policies,
        "test_overall": test_overall,
        "test_by_host": by_host,
        "test_by_regime3": by_regime3,
        "test_dec_extrapolation": dec_extrap,
        "test_by_shift": by_shift,
        "paired_tests": paired,
    }


def cmd_collect(args: argparse.Namespace) -> int:
    from chronos import Chronos2Pipeline

    print("=== [COLLECT] Loading Model_U_30min & Model_U_10min ===", flush=True)
    pipe_30m = Chronos2Pipeline.from_pretrained(
        args.model_30m, device_map=args.device, local_files_only=args.local_files_only
    )
    pipe_10m = Chronos2Pipeline.from_pretrained(
        args.model_10m, device_map=args.device, local_files_only=args.local_files_only
    )

    print("=== [COLLECT 1/2] Training hosts strict time-holdout validation ===", flush=True)
    val_meta, val_arr = collect_dual_predictions(
        pipe_30m=pipe_30m,
        pipe_10m=pipe_10m,
        data_dir=args.data_dir,
        hosts=args.val_hosts,
        target=args.target,
        segment_id=args.segment_id,
        start_after=args.val_start_after,
        num_origins=args.val_num_origins,
        batch_size=args.batch_size,
    )
    save_split_cache(args.cache_dir, "val", val_meta, val_arr)

    print("=== [COLLECT 2/2] Isolated 5 blind test hosts ===", flush=True)
    test_meta, test_arr = collect_dual_predictions(
        pipe_30m=pipe_30m,
        pipe_10m=pipe_10m,
        data_dir=args.data_dir,
        hosts=args.test_hosts,
        target=args.target,
        segment_id=args.segment_id,
        start_after=args.test_start_after,
        num_origins=args.test_num_origins,
        batch_size=args.batch_size,
    )
    save_split_cache(args.cache_dir, "test", test_meta, test_arr)

    manifest = {
        "model_30m": args.model_30m,
        "model_10m": args.model_10m,
        "target": args.target,
        "val_hosts": args.val_hosts,
        "test_hosts": args.test_hosts,
        "val_samples": len(val_meta),
        "test_samples": len(test_meta),
        "val_start_after": args.val_start_after,
        "test_start_after": args.test_start_after,
        "quantile_levels": QUANTILE_LEVELS,
    }
    (args.cache_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"COLLECT_DONE val={len(val_meta)} test={len(test_meta)} dir={args.cache_dir}", flush=True)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    val_samples = load_split_cache(args.cache_dir, "val")
    test_samples = load_split_cache(args.cache_dir, "test")
    print(f"Loaded cache: val={len(val_samples)} samples, test={len(test_samples)} samples", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== [SUITE A] Unified 30min Public Anchor & Baseline (p0_30m vs p0_30m) ===", flush=True)
    suite_30m = run_anchor_suite(val_samples, test_samples, anchor_key="p0_30m", baseline_key="p0_30m")

    print("\n=== [SUITE B] Strict Real-Time 10min Anchor & Baseline (p0_10m vs p0_10m) ===", flush=True)
    suite_10m = run_anchor_suite(val_samples, test_samples, anchor_key="p0_10m", baseline_key="p0_10m")

    # 额外拆解：在 30min 公共基准上，比较纯实时锚点 p0_10m（0 模型权重）vs 实时锚点+V2 主策略，明确区分“鲜活锚点红利”与“模型净增量”
    p10_only_preds = [np.full(96, float(s["p0_10m"]), dtype=np.float64) for s in test_samples]
    p10_vs_30m_base = evaluate_predictions(test_samples, p10_only_preds, baseline_key="p0_30m")

    prim10_name = suite_10m["selected_primary_6h_safe"]
    prim10_preds = apply_policy(test_samples, suite_10m["fitted_policies"][prim10_name])
    prim10_vs_30m_base = evaluate_predictions(test_samples, prim10_preds, baseline_key="p0_30m")

    full_report = {
        "n_val_samples": len(val_samples),
        "n_test_samples": len(test_samples),
        "suite_30m_public": suite_30m,
        "suite_10m_realtime": suite_10m,
        "decomposition_10m_on_30m_public_base": {
            "p0_10m_persistence_only": p10_vs_30m_base,
            "primary_10m_policy_name": prim10_name,
            "primary_10m_policy_total": prim10_vs_30m_base,
        },
    }
    out_report = args.output_dir / "regime_blend_v2_report.json"
    out_report.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 导出生产直接可用的双口径策略文件
    deploy_policy = {
        "version": "v2",
        "target": "洁净室压力(mBar)",
        "public_30m_primary_6h_safe": {
            "name": suite_30m["selected_primary_6h_safe"],
            "policy": suite_30m["fitted_policies"][suite_30m["selected_primary_6h_safe"]],
        },
        "public_30m_primary_2d": {
            "name": suite_30m["selected_primary_2d"],
            "policy": suite_30m["fitted_policies"][suite_30m["selected_primary_2d"]],
        },
        "realtime_10m_primary_6h_safe": {
            "name": suite_10m["selected_primary_6h_safe"],
            "policy": suite_10m["fitted_policies"][suite_10m["selected_primary_6h_safe"]],
        },
        "realtime_10m_primary_2d": {
            "name": suite_10m["selected_primary_2d"],
            "policy": suite_10m["fitted_policies"][suite_10m["selected_primary_2d"]],
        },
    }
    (args.output_dir / "blend_policy_v2.json").write_text(
        json.dumps(deploy_policy, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nEVALUATE_DONE report={out_report}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("collect", help="在 GPU 上一次性推理并缓存 30min + 10min 全分位数轨迹")
    pc.add_argument("--model-30m", required=True)
    pc.add_argument("--model-10m", required=True)
    pc.add_argument("--data-dir", type=Path, required=True)
    pc.add_argument("--val-hosts", nargs="+", required=True)
    pc.add_argument("--test-hosts", nargs="+", required=True)
    pc.add_argument("--target", default="洁净室压力(mBar)")
    pc.add_argument("--segment-id", default="2026-11_12")
    pc.add_argument("--val-start-after", default="2026-12-03T00:00:00")
    pc.add_argument("--test-start-after", default="2026-11-04T00:00:00")
    pc.add_argument("--val-num-origins", type=int, default=20)
    pc.add_argument("--test-num-origins", type=int, default=80)
    pc.add_argument("--batch-size", type=int, default=64)
    pc.add_argument("--device", default="cuda")
    pc.add_argument(
        "--local-files-only",
        action="store_true",
        help="仅使用本地缓存权重，不访问 HuggingFace Hub（默认 False）",
    )
    pc.add_argument("--cache-dir", type=Path, required=True)

    pe = sub.add_parser("evaluate", help="从离线缓存执行严格嵌套 LOHO-CV 与隔离盲测")
    pe.add_argument("--cache-dir", type=Path, required=True)
    pe.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.cmd == "collect":
        return cmd_collect(args)
    if args.cmd == "evaluate":
        return cmd_evaluate(args)
    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
