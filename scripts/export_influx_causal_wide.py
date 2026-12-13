#!/usr/bin/env python3
"""从 InfluxDB 按严格因果右闭右标（aggregateWindow timeSrc="_stop"）导出多机台 10min & 30min 宽表。

设计要点：
1. 严格复刻 prepare_data.py 的因果口径：
   - 状态/布尔字段用 `max`，连续数值字段用 `mean`；
   - 窗口时间戳使用窗口右端点 `_stop`（右闭右标，零前视泄漏）；
   - 目标列绝不插值、绝不向过去回填，且显式写出 `<target>__observed` 原始观测掩码；
   - 设定值仅纯因果 `ffill`，非设定值非目标协变量仅有限步纯因果 `ffill(limit=...)`。
2. 直接在 InfluxDB 服务端完成 10min 聚合，再本地严格因果二次聚合出 30min，
   避免下载数十 GB 的 2 秒级原始长表，几分钟即可拉取数十台机台完整 40 天数据。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from features import (  # noqa: E402
    COVARIATES,
    INPUT_FEATURES,
    OUTPUT_FEATURES,
    SETPOINT_FEATURES,
    STATE_FEATURES,
    observed_col_name,
)

INFLUX_URL = "https://influxdb.light-x.cn"
INFLUX_ORG = "LightX"
INFLUX_BUCKET = "SLM_3DPrinter_Sensors_CN"

DEFAULT_TRAIN_HOSTS = [
    "02-X450-2",
    "03-X450-3",
    "05-X450H-1",
    "07-X450H-2",
    "10-X450C-2",
    "08-X880-2",
    "11-X880-3",
    "12-X880-4",
    "13-X880-5",
    "15-X880-7",
    "16-X880-8",
    "17-X880-9",
    "18-X880-10",
    "19-X880-11",
    "20-X880-12",
    "21-X880-13",
    "22-X880-14",
]

DEFAULT_TEST_HOSTS = [
    "04-X450-4",
    "23-X450H-3",
    "24-X450H-4",
    "06-X880-1",
    "14-X880-6",
]

DEFAULT_FLEET_HOSTS = DEFAULT_TRAIN_HOSTS + DEFAULT_TEST_HOSTS


def resolve_token(token_arg: str | None, token_file: Path | None) -> str:
    """按优先级解析 InfluxDB Token：--token > 环境变量 INFLUX_TOKEN > --token-file。"""
    if token_arg:
        return token_arg.strip()
    env_tok = os.environ.get("INFLUX_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if token_file is not None and token_file.exists():
        text = token_file.read_text(encoding="utf-8").strip()
        m = re.search(r"(?:token\s*=\s*)?[`\"']?([^\s`\"']{20,})", text, re.I)
        if m:
            return m.group(1)
    raise SystemExit(
        "未提供 InfluxDB Token。请设置环境变量 INFLUX_TOKEN，"
        "或传入 --token <TOKEN> / --token-file <PATH>。"
    )


def flux_query(token: str, url: str, org: str, flux: str, timeout: int = 180) -> str:
    q = urllib.parse.urlencode({"org": org})
    req = urllib.request.Request(
        f"{url.rstrip('/')}/api/v2/query?{q}",
        data=flux.encode("utf-8"),
        headers={
            "Authorization": f"Token {token}",
            "Accept": "application/csv",
            "Content-Type": "application/vnd.flux",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def parse_flux_agg_csv(csv_text: str) -> pd.DataFrame:
    """解析 Flux aggregateWindow 返回的 CSV 为 (time, field, value) 长表。"""
    rows = []
    header = None
    for row in csv.reader(io.StringIO(csv_text)):
        if not row or row[0].startswith("#"):
            continue
        if len(row) > 1 and row[1] == "result":
            header = row
            continue
        if header and len(row) == len(header):
            rec = dict(zip(header, row))
            t = rec.get("_time")
            f = rec.get("_field")
            v = rec.get("_value")
            if not t or not f or v in (None, ""):
                continue
            if v in ("true", "True"):
                val = 1.0
            elif v in ("false", "False"):
                val = 0.0
            else:
                try:
                    val = float(v)
                except ValueError:
                    continue
            rows.append((t, f, val))
    if not rows:
        return pd.DataFrame(columns=["time", "field", "value"])
    df = pd.DataFrame(rows, columns=["time", "field", "value"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def _fetch_host_10m_long(
    token: str, url: str, org: str, bucket: str, host: str, start_utc: str, stop_utc: str
) -> pd.DataFrame:
    """分两批（数值列 mean + 状态列 max）在 InfluxDB 服务端按 10m 右闭右标聚合拉取。"""
    state_set = set(STATE_FEATURES) | {c for c in COVARIATES if c.endswith("运行")}
    max_fields = sorted(f for f in INPUT_FEATURES if f in state_set)
    mean_fields = sorted(f for f in INPUT_FEATURES if f not in state_set)

    parts = []
    for fn, fields in [("mean", mean_fields), ("max", max_fields)]:
        if not fields:
            continue
        cond = " or ".join(f'r._field == "{f}"' for f in fields)
        # 按 10 天分块拉取，防止单次 Flux 查询超时
        cur = pd.Timestamp(start_utc)
        end = pd.Timestamp(stop_utc)
        while cur < end:
            nxt = min(cur + pd.Timedelta(days=10), end)
            flux = f'''
from(bucket: "{bucket}")
  |> range(start: {cur.strftime("%Y-%m-%dT%H:%M:%SZ")}, stop: {nxt.strftime("%Y-%m-%dT%H:%M:%SZ")})
  |> filter(fn: (r) => r.host == "{host}" and ({cond}))
  |> toFloat()
  |> aggregateWindow(every: 10m, fn: {fn}, createEmpty: false, timeSrc: "_stop")
  |> keep(columns: ["_time", "_field", "_value"])
'''
            txt = flux_query(token, url, org, flux, timeout=180)
            df_chunk = parse_flux_agg_csv(txt)
            if not df_chunk.empty:
                parts.append(df_chunk)
            cur = nxt

    if not parts:
        return pd.DataFrame(columns=["time", "field", "value"])
    return pd.concat(parts, ignore_index=True)


def build_causal_wide_from_10m_long(
    long_df: pd.DataFrame,
    host: str,
    start_utc: pd.Timestamp,
    stop_utc: pd.Timestamp,
    freq: str = "10min",
    interp_limit: int = 2,
) -> tuple[pd.DataFrame, dict]:
    """将 10min 右闭右标聚合长表规范化为 10min 或 30min 严格因果宽表。"""
    wide_raw = (
        long_df.drop_duplicates(["time", "field"], keep="last")
        .pivot(index="time", columns="field", values="value")
        .sort_index()
    )
    for col in INPUT_FEATURES:
        if col not in wide_raw.columns:
            wide_raw[col] = np.nan
    wide_raw = wide_raw[INPUT_FEATURES]

    # 对齐到整网格（10min 或由 10min 二次右闭右标聚合到 30min）
    state_set = set(STATE_FEATURES) | {c for c in COVARIATES if c.endswith("运行")}
    if freq != "10min":
        agg_map = {c: ("max" if c in state_set else "mean") for c in INPUT_FEATURES}
        wide_raw = wide_raw.resample(freq, closed="right", label="right").agg(agg_map)

    grid_start = pd.Timestamp(start_utc).ceil(freq)
    grid_stop = pd.Timestamp(stop_utc).floor(freq)
    full_index = pd.date_range(grid_start, grid_stop, freq=freq, tz="UTC")
    wide = wide_raw.reindex(full_index)
    wide.index.name = "time"

    # 目标原始观测掩码（零插值）
    obs_cols = []
    for t in OUTPUT_FEATURES:
        oc = observed_col_name(t)
        wide[oc] = wide[t].notna().astype(bool)
        obs_cols.append(oc)

    # 设定值纯因果前向保持，记录 setpoints_available
    wide[SETPOINT_FEATURES] = wide[SETPOINT_FEATURES].ffill()
    wide["setpoints_available"] = wide[SETPOINT_FEATURES].notna().all(axis=1).astype("float32")

    # 非设定值非目标协变量纯因果有限步 ffill
    cov_fill = [c for c in COVARIATES if c not in SETPOINT_FEATURES]
    if interp_limit > 0 and cov_fill:
        wide[cov_fill] = wide[cov_fill].ffill(limit=interp_limit)

    out = wide.reset_index().rename(columns={"time": "timestamp"})
    out["timestamp"] = out["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    out.insert(0, "item_id", host)
    out.insert(1, "segment_id", "2026-11_12")
    ordered = ["item_id", "segment_id", "timestamp"] + OUTPUT_FEATURES + COVARIATES + ["setpoints_available"] + obs_cols
    out = out[ordered]

    cov = {
        "host": host,
        "family": host.split("-")[1] if "-" in host else "unknown",
        "freq": freq,
        "rows": int(len(out)),
        "timestamp_min": str(out["timestamp"].min()),
        "timestamp_max": str(out["timestamp"].max()),
        "target_observed_counts": {t: int(out[observed_col_name(t)].sum()) for t in OUTPUT_FEATURES},
        "target_observed_fraction": {t: float(out[observed_col_name(t)].mean()) for t in OUTPUT_FEATURES},
        "setpoints_available_fraction": float(out["setpoints_available"].mean()),
    }
    return out, cov


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hosts", nargs="+", default=DEFAULT_FLEET_HOSTS, help="默认拉取全厂 22 台正常机台（17 训练 + 5 测试）")
    p.add_argument("--start", default="2026-11-03T08:10:00Z")
    p.add_argument("--stop", default="2026-12-13T00:00:00Z")
    p.add_argument("--url", default=INFLUX_URL, help="InfluxDB 地址")
    p.add_argument("--org", default=INFLUX_ORG, help="InfluxDB Organization")
    p.add_argument("--bucket", default=INFLUX_BUCKET, help="InfluxDB Bucket")
    p.add_argument("--token", default=None, help="InfluxDB Token（优先于 INFLUX_TOKEN 环境变量）")
    p.add_argument("--token-file", type=Path, default=None, help="可选，从本地文件读取 InfluxDB Token")
    p.add_argument("--workers", type=int, default=1, help="并发拉取机台数（建议 1~3）")
    p.add_argument("--skip-existing", action="store_true", help="若 10min 与 30min 文件均已存在则跳过")
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def _export_one_host(
    token: str, url: str, org: str, bucket: str, host: str, start_str: str, stop_str: str, output_dir: Path, skip_existing: bool
) -> tuple[str, dict]:
    p10 = output_dir / f"{host}_cross_family_17f_10min.parquet"
    p30 = output_dir / f"{host}_cross_family_17f_30min.parquet"
    if skip_existing and p10.exists() and p30.exists():
        print(f"  [skip] {host} already exported", flush=True)
        return host, {"skipped": True}

    start_ts = pd.Timestamp(start_str)
    stop_ts = pd.Timestamp(stop_str)
    print(f"  [fetch] {host} ({start_str} .. {stop_str})...", flush=True)
    long_df = _fetch_host_10m_long(token, url, org, bucket, host, start_str, stop_str)
    if long_df.empty:
        print(f"  [WARN] empty data for {host}", flush=True)
        return host, {"empty": True}

    host_cov = {}
    for freq, ilim in [("10min", 2), ("30min", 1)]:
        df_w, cov = build_causal_wide_from_10m_long(
            long_df=long_df,
            host=host,
            start_utc=start_ts,
            stop_utc=stop_ts,
            freq=freq,
            interp_limit=ilim,
        )
        out_p = output_dir / f"{host}_cross_family_17f_{freq}.parquet"
        df_w.to_parquet(out_p, index=False)
        host_cov[freq] = cov
        print(
            f"  -> {out_p.name}: rows={cov['rows']} obs={cov['target_observed_fraction']['洁净室压力(mBar)']:.3f} "
            f"sp_avail={cov['setpoints_available_fraction']:.3f}",
            flush=True,
        )
    return host, host_cov


def main() -> int:
    args = parse_args()
    token = resolve_token(args.token, args.token_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {"start_utc": args.start, "stop_utc": args.stop, "hosts": {}}
    if args.workers <= 1:
        for host in args.hosts:
            h, cov = _export_one_host(
                token, args.url, args.org, args.bucket, host, args.start, args.stop, args.output_dir, args.skip_existing
            )
            manifest["hosts"][h] = cov
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    _export_one_host,
                    token,
                    args.url,
                    args.org,
                    args.bucket,
                    h,
                    args.start,
                    args.stop,
                    args.output_dir,
                    args.skip_existing,
                )
                for h in args.hosts
            ]
            for fut in as_completed(futs):
                h, cov = fut.result()
                manifest["hosts"][h] = cov

    m_path = args.output_dir / "fleet_manifest.json"
    m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"EXPORT_DONE total_hosts={len(manifest['hosts'])} manifest={m_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
