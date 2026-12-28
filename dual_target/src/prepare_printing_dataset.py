"""Prepare and segment 10-minute device Parquet files."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from features_12 import (  # noqa: E402
    CONTINUOUS_FEATURES,
    EXCLUDED_FAULT_HOSTS,
    INPUT_FEATURES_12,
    ISOLATED_TEST_HOSTS,
    OUTPUT_FEATURES,
    PRIMARY_TARGET,
    TRAIN_HOSTS_ALL,
    TRAIN_HOSTS_X450,
    VAL_CUTOFF_UTC,
    WINDOW_SPECS,
    host_family,
    host_group,
    observed_col_name,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_quality_rules(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")).get("features", {})


def apply_quality_rules(df: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, dict]:
    """按物理边界规则清洗数据：越界点置 NaN，底噪归零，绝不使用分位数裁剪。

    返回清洗后的副本与每个特征的清洗统计字典。
    """
    out = df.copy()
    stats: dict[str, dict] = {}
    for col, rule in rules.items():
        if col not in out.columns:
            continue
        if not any(k in rule for k in ("min_valid", "max_valid", "zero_snap_abs_lt")):
            continue
        s = out[col].astype(np.float64)
        col_stat: dict[str, int] = {}

        if "zero_snap_abs_lt" in rule:
            thr = float(rule["zero_snap_abs_lt"])
            mask_snap = s.notna() & (s.abs() < thr) & (s != 0.0)
            col_stat["snapped_to_zero"] = int(mask_snap.sum())
            s = s.mask(mask_snap, 0.0)

        if "min_valid" in rule:
            mn = float(rule["min_valid"])
            mask_lo = s.notna() & (s < mn)
            col_stat["below_min_masked"] = int(mask_lo.sum())
            s = s.mask(mask_lo, np.nan)

        if "max_valid" in rule:
            mx = float(rule["max_valid"])
            mask_hi = s.notna() & (s > mx)
            col_stat["above_max_masked"] = int(mask_hi.sum())
            s = s.mask(mask_hi, np.nan)

        out[col] = s
        stats[col] = col_stat
    return out, stats


def split_and_trim_print_segments(
    df: pd.DataFrame,
    trim_head: int = 0,
    trim_tail: int = 0,
    min_seg_len: int = 12,
    layer_drop_threshold: float = 50.0,
    cov_ffill_limit: int = 2,
) -> tuple[pd.DataFrame, int]:
    """按 `打印层 > 0`（gap=0 + 层数显著回落切新任务）切分连续打印段并可选裁首尾边缘。

    重要纪律：
    - 目标列（H13压差、洁净室压力）绝不插值或 ffill，仅保留清洗后的原始观测与 __observed 掩码；
    - 仅非目标协变量在每个段内部独立执行有限步因果 ffill(limit=cov_ffill_limit)，绝不跨段传递。
    """
    layer = df["打印层"].to_numpy(dtype=np.float64)
    is_print = np.isfinite(layer) & (layer > 0.0)
    n = len(df)

    raw_spans: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not is_print[i]:
            i += 1
            continue
        seg_start = i
        prev_layer = layer[i]
        i += 1
        while i < n and is_print[i]:
            if layer[i] < prev_layer - layer_drop_threshold and layer[i] <= 0.3 * prev_layer:
                raw_spans.append((seg_start, i))
                seg_start = i
            prev_layer = layer[i]
            i += 1
        raw_spans.append((seg_start, i))

    obs_cols = [observed_col_name(t) for t in OUTPUT_FEATURES]
    non_target_covs = [f for f in INPUT_FEATURES_12 if f not in OUTPUT_FEATURES]

    seg_frames: list[pd.DataFrame] = []
    seg_idx = 0
    for s, e in raw_spans:
        ts_start = s + trim_head
        ts_end = e - trim_tail
        if (ts_end - ts_start) < min_seg_len:
            continue
        sub = df.iloc[ts_start:ts_end].copy().reset_index(drop=True)
        # 校验段内严格 10min 等间隔
        diffs = sub["timestamp"].diff().dropna()
        if len(diffs) > 0 and not (diffs == pd.Timedelta(minutes=10)).all():
            raise ValueError(f"段内出现非 10min 间隔: {sub['item_id'].iloc[0]} [{s}:{e}]")

        # 记录目标原始观测掩码（在任何操作之前，严格基于清洗后的真实值）
        for t in OUTPUT_FEATURES:
            sub[observed_col_name(t)] = sub[t].notna().astype(bool)

        # 仅非目标协变量执行段内因果有限步 ffill
        if cov_ffill_limit > 0:
            sub[non_target_covs] = sub[non_target_covs].ffill(limit=cov_ffill_limit)

        sub.insert(1, "segment_id", f"seg_{seg_idx:04d}")
        seg_frames.append(sub[["item_id", "segment_id", "timestamp"] + INPUT_FEATURES_12 + obs_cols])
        seg_idx += 1

    if not seg_frames:
        empty_cols = ["item_id", "segment_id", "timestamp"] + INPUT_FEATURES_12 + obs_cols
        return pd.DataFrame(columns=empty_cols), 0
    return pd.concat(seg_frames, ignore_index=True), seg_idx


def collect_eval_origins(
    host_frames: dict[str, pd.DataFrame],
    hosts: list[str],
    cutoff_ts: pd.Timestamp | None,
    stride: int = 36,
    min_obs_rate: float = 0.95,
) -> dict[str, list[dict]]:
    """生成对齐的滚动评估起点清单（覆盖 12h_to_12h / 12h_to_24h / 24h_to_48h）。

    约束：
    - 整个 [seq_len + pred_len] 窗口严格落在单个 segment_id 内部；
    - 若指定 cutoff_ts（验证集），则 input_start > cutoff_ts；
    - 对所有 OUTPUT_FEATURES 目标均满足未来窗口观测率 >= min_obs_rate 且上下文至少有 1 个真实观测点
      （确保不同目标/模型评估起点完全一致对齐）。
    """
    origins: dict[str, list[dict]] = {name: [] for name in WINDOW_SPECS}
    for spec_name, (seq_len, pred_len) in WINDOW_SPECS.items():
        total_len = seq_len + pred_len
        for host in sorted(hosts):
            df = host_frames[host]
            if df.empty:
                continue
            for seg_id, grp in df.groupby("segment_id", sort=True):
                grp = grp.sort_values("timestamp").reset_index(drop=True)
                n = len(grp)
                if n < total_len:
                    continue
                ts_arr = grp["timestamp"].to_numpy()
                obs_mats = {
                    t: grp[observed_col_name(t)].to_numpy(dtype=bool)
                    for t in OUTPUT_FEATURES
                }
                for st in range(0, n - total_len + 1, stride):
                    in_start = pd.Timestamp(ts_arr[st])
                    if cutoff_ts is not None and in_start <= cutoff_ts:
                        continue
                    ok = True
                    for t in OUTPUT_FEATURES:
                        ctx_obs = obs_mats[t][st : st + seq_len]
                        fut_obs = obs_mats[t][st + seq_len : st + total_len]
                        if not ctx_obs.any() or float(fut_obs.mean()) < min_obs_rate:
                            ok = False
                            break
                    if not ok:
                        continue
                    origin_ts = pd.Timestamp(ts_arr[st + seq_len - 1])
                    end_ts = pd.Timestamp(ts_arr[st + total_len - 1])
                    origins[spec_name].append({
                        "host": host,
                        "family": host_family(host),
                        "group": host_group(host),
                        "segment_id": str(seg_id),
                        "start_idx": int(st),
                        "input_start": in_start.strftime("%Y-%m-%dT%H:%M:%S"),
                        "origin_ts": origin_ts.strftime("%Y-%m-%dT%H:%M:%S"),
                        "end_ts": end_ts.strftime("%Y-%m-%dT%H:%M:%S"),
                        "seq_len": int(seq_len),
                        "pred_len": int(pred_len),
                    })
    return origins


def build_variant(
    raw_dir: Path,
    out_dir: Path,
    rules: dict,
    variant_name: str,
    trim_head: int,
    trim_tail: int,
    cutoff_ts: pd.Timestamp,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_hosts = sorted(TRAIN_HOSTS_ALL + ISOLATED_TEST_HOSTS)
    if len(all_hosts) != len(set(all_hosts)):
        raise ValueError("Device IDs must be unique across all splits")
    assert not set(all_hosts).intersection(EXCLUDED_FAULT_HOSTS), "故障机台误入构建清单"
    assert not set(TRAIN_HOSTS_ALL).intersection(ISOLATED_TEST_HOSTS), "训练与隔离盲测机台存在重叠"

    host_frames: dict[str, pd.DataFrame] = {}
    host_manifest: dict[str, dict] = {}
    total_clean_stats: dict[str, dict[str, int]] = {}

    for host in all_hosts:
        src = raw_dir / f"{host}_12f_10min.parquet"
        if not src.exists():
            raise FileNotFoundError(f"缺少审计原始文件: {src}")
        raw_df = pd.read_parquet(src)
        if not raw_df["item_id"].eq(host).all():
            raise ValueError(f"item_id mismatch in {src}")
        raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"], utc=True).dt.tz_localize(None)
        if raw_df.timestamp.isna().any() or raw_df.timestamp.duplicated().any() or not raw_df.timestamp.dt.floor("10min").eq(raw_df.timestamp).all():
            raise ValueError(f"Invalid timestamps in {src}")
        raw_df[INPUT_FEATURES_12] = raw_df[INPUT_FEATURES_12].astype(float)
        if np.isinf(raw_df[INPUT_FEATURES_12].to_numpy()).any():
            raise ValueError(f"Infinite sensor values in {src}")
        raw_df = raw_df.sort_values("timestamp").reset_index(drop=True)

        cleaned_df, clean_stat = apply_quality_rules(raw_df, rules)
        for col, st_dict in clean_stat.items():
            agg = total_clean_stats.setdefault(col, {})
            for k, v in st_dict.items():
                agg[k] = agg.get(k, 0) + v

        seg_df, n_segs = split_and_trim_print_segments(
            cleaned_df,
            trim_head=trim_head,
            trim_tail=trim_tail,
            min_seg_len=12,
            layer_drop_threshold=50.0,
            cov_ffill_limit=2,
        )
        dst = out_dir / f"{host}_printing_12f_10min.parquet"
        seg_df.to_parquet(dst, index=False)
        host_frames[host] = seg_df
        host_manifest[host] = {
            "role": "isolated_test" if host in ISOLATED_TEST_HOSTS else "train_val",
            "family": host_family(host),
            "group": host_group(host),
            "rows": int(len(seg_df)),
            "n_segments": int(n_segs),
            "print_hours": round(len(seg_df) * 10.0 / 60.0, 2),
            "h13_obs_rate": round(float(seg_df[observed_col_name("H13压差(mBar)")].mean()), 6) if len(seg_df) else 0.0,
            "cr_obs_rate": round(float(seg_df[observed_col_name("洁净室压力(mBar)")].mean()), 6) if len(seg_df) else 0.0,
            "cleaning_counts": clean_stat,
            "sha256": sha256_file(dst),
            "file": dst.name,
        }

    # 生成严格对齐的评估起点清单
    val_origins = collect_eval_origins(host_frames, TRAIN_HOSTS_ALL, cutoff_ts=cutoff_ts, stride=36, min_obs_rate=0.95)
    test_origins = collect_eval_origins(host_frames, ISOLATED_TEST_HOSTS, cutoff_ts=None, stride=36, min_obs_rate=0.95)

    # 零泄漏断言
    for spec_name, items in val_origins.items():
        for it in items:
            assert it["host"] in TRAIN_HOSTS_ALL
            assert pd.Timestamp(it["input_start"]) > cutoff_ts
    for spec_name, items in test_origins.items():
        for it in items:
            assert it["host"] in ISOLATED_TEST_HOSTS

    (out_dir / "eval_origins_val.json").write_text(json.dumps(val_origins, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "eval_origins_test.json").write_text(json.dumps(test_origins, ensure_ascii=False, indent=2), encoding="utf-8")

    # 统计汇总
    val_summary = {
        k: {
            "total": len(v),
            "x450": sum(1 for x in v if x["group"] == "X450_FAMILY"),
            "x880": sum(1 for x in v if x["group"] == "X880"),
        }
        for k, v in val_origins.items()
    }
    test_summary = {
        k: {
            "total": len(v),
            "x450": sum(1 for x in v if x["group"] == "X450_FAMILY"),
            "x880": sum(1 for x in v if x["group"] == "X880"),
        }
        for k, v in test_origins.items()
    }

    manifest = {
        "variant": variant_name,
        "trim_head_steps": trim_head,
        "trim_tail_steps": trim_tail,
        "val_cutoff_utc": VAL_CUTOFF_UTC,
        "features_12": INPUT_FEATURES_12,
        "output_features": OUTPUT_FEATURES,
        "train_hosts_x450": TRAIN_HOSTS_X450,
        "train_hosts_all": TRAIN_HOSTS_ALL,
        "isolated_test_hosts": ISOLATED_TEST_HOSTS,
        "total_cleaning_counts": total_clean_stats,
        "eval_origins_val_summary": val_summary,
        "eval_origins_test_summary": test_summary,
        "hosts": host_manifest,
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{variant_name}] 完成！val_origins={val_summary}  test_origins={test_summary}", flush=True)
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--rules", type=Path, default=ROOT / "config" / "plc_feature_quality_rules.json")
    p.add_argument("--output-dir", type=Path, default=ROOT / "data" / "prepared")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    rules = load_quality_rules(args.rules)
    cutoff_ts = pd.Timestamp(VAL_CUTOFF_UTC)

    build_variant(args.raw_dir, args.output_dir / "trim2", rules, "trim2", trim_head=2, trim_tail=2, cutoff_ts=cutoff_ts)
    build_variant(args.raw_dir, args.output_dir / "raw_edge", rules, "raw_edge", trim_head=0, trim_tail=0, cutoff_ts=cutoff_ts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
