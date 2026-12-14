#!/usr/bin/env python3
"""从 InfluxDB 按严格因果右闭右标（aggregateWindow every: 5m, timeSrc="_stop"）导出全厂 22 台机台 5min 宽表。

设计口径：
1. 与 10min/30min 管线 100% 一致的 17 个红框特征与因果规则：
   - 状态/计数列（STATE_FEATURES + `*运行`）用 `max`，连续物理量用 `mean`；
   - 窗口时间戳使用右端点 `_stop`（右闭右标，零前视泄漏）；
   - 目标列（`洁净室压力(mBar)`, `H13压差(mBar)`）严禁插值与向过去回填，显式写出 `<target>__observed` 掩码；
   - 设定值纯因果 `ffill`，非设定值非目标协变量纯因果有限步 `ffill(limit=4)`（20 分钟，与 10min 的 limit=2 物理时长一致）。
2. 输出 `<host>_fleet_17f_5min.parquet` 与 `fleet_5min_manifest.json`。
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
ROOT = HERE.parent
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


def flux_query(token: str, url: str, org: str, flux: str, timeout: int = 240) -> str:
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


def _fetch_host_5m_long(
    token: str,
    url: str,
    org: str,
    bucket: str,
    host: str,
    start_utc: str,
    stop_utc: str,
    chunk_days: int = 10,
) -> pd.DataFrame:
    """分两批（数值列 mean + 状态列 max）在 InfluxDB 服务端按 5m 右闭右标聚合拉取。"""
    state_set = set(STATE_FEATURES) | {c for c in COVARIATES if c.endswith("运行")}
    max_fields = sorted(f for f in INPUT_FEATURES if f in state_set)
    mean_fields = sorted(f for f in INPUT_FEATURES if f not in state_set)

    parts = []
    for fn, fields in [("mean", mean_fields), ("max", max_fields)]:
        if not fields:
            continue
        cond = " or ".join(f'r._field == "{f}"' for f in fields)
        cur = pd.Timestamp(start_utc)
        end = pd.Timestamp(stop_utc)
        while cur < end:
            nxt = min(cur + pd.Timedelta(days=chunk_days), end)
            flux = f'''
from(bucket: "{bucket}")
  |> range(start: {cur.strftime("%Y-%m-%dT%H:%M:%SZ")}, stop: {nxt.strftime("%Y-%m-%dT%H:%M:%SZ")})
  |> filter(fn: (r) => r.host == "{host}" and ({cond}))
  |> toFloat()
  |> aggregateWindow(every: 5m, fn: {fn}, createEmpty: false, timeSrc: "_stop")
  |> keep(columns: ["_time", "_field", "_value"])
'''
            txt = flux_query(token, url, org, flux, timeout=240)
            df_chunk = parse_flux_agg_csv(txt)
            if not df_chunk.empty:
                parts.append(df_chunk)
            cur = nxt

    if not parts:
        return pd.DataFrame(columns=["time", "field", "value"])
    return pd.concat(parts, ignore_index=True)


def build_causal_wide_from_5m_long(
    long_df: pd.DataFrame,
    host: str,
    start_utc: pd.Timestamp,
    stop_utc: pd.Timestamp,
    interp_limit: int = 4,
) -> tuple[pd.DataFrame, dict]:
    """将 5min 右闭右标聚合长表规范化为 5min 严格因果宽表。"""
    wide_raw = (
        long_df.drop_duplicates(["time", "field"], keep="last")
        .pivot(index="time", columns="field", values="value")
        .sort_index()
    )
    for col in INPUT_FEATURES:
        if col not in wide_raw.columns:
            wide_raw[col] = np.nan
    wide_raw = wide_raw[INPUT_FEATURES]

    grid_start = pd.Timestamp(start_utc).ceil("5min")
    grid_stop = pd.Timestamp(stop_utc).floor("5min")
    full_index = pd.date_range(grid_start, grid_stop, freq="5min", tz="UTC")
    wide = wide_raw.reindex(full_index)
    wide.index.name = "time"

    obs_cols = []
    for t in OUTPUT_FEATURES:
        oc = observed_col_name(t)
        wide[oc] = wide[t].notna().astype(bool)
        obs_cols.append(oc)

    # 设定值纯因果前向保持；非设定值非目标协变量纯因果有限步 ffill(limit=4) (20min)
    wide[SETPOINT_FEATURES] = wide[SETPOINT_FEATURES].ffill()
    wide["setpoints_available"] = wide[SETPOINT_FEATURES].notna().all(axis=1).astype("float32")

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
        "freq": "5min",
        "rows": int(len(out)),
        "timestamp_min": str(out["timestamp"].min()),
        "timestamp_max": str(out["timestamp"].max()),
        "target_observed_counts": {t: int(out[observed_col_name(t)].sum()) for t in OUTPUT_FEATURES},
        "target_observed_fraction": {t: float(out[observed_col_name(t)].mean()) for t in OUTPUT_FEATURES},
        "setpoints_available_fraction": float(out["setpoints_available"].mean()),
    }
    return out, cov


def _export_one_host(
    token: str,
    url: str,
    org: str,
    bucket: str,
    host: str,
    start_str: str,
    stop_str: str,
    chunk_days: int,
    output_dir: Path,
    skip_existing: bool,
) -> tuple[str, dict]:
    out_p = output_dir / f"{host}_fleet_17f_5min.parquet"
    if skip_existing and out_p.exists():
        print(f"  [skip] {host} already exported", flush=True)
        df_ex = pd.read_parquet(out_p, columns=["timestamp", observed_col_name("洁净室压力(mBar)"), "setpoints_available"])
        return host, {
            "host": host,
            "freq": "5min",
            "rows": int(len(df_ex)),
            "target_observed_fraction": {"洁净室压力(mBar)": float(df_ex[observed_col_name("洁净室压力(mBar)")].mean())},
            "setpoints_available_fraction": float(df_ex["setpoints_available"].mean()),
            "skipped": True,
        }

    print(f"  [fetch] {host} 5min ({start_str} .. {stop_str})...", flush=True)
    long_df = _fetch_host_5m_long(token, url, org, bucket, host, start_str, stop_str, chunk_days=chunk_days)
    if long_df.empty:
        print(f"  [WARN] empty data for {host}", flush=True)
        return host, {"empty": True}

    df_w, cov = build_causal_wide_from_5m_long(
        long_df=long_df,
        host=host,
        start_utc=pd.Timestamp(start_str),
        stop_utc=pd.Timestamp(stop_str),
        interp_limit=4,
    )
    df_w.to_parquet(out_p, index=False)
    print(
        f"  -> {out_p.name}: rows={cov['rows']} obs={cov['target_observed_fraction']['洁净室压力(mBar)']:.3f} "
        f"sp_avail={cov['setpoints_available_fraction']:.3f}",
        flush=True,
    )
    return host, cov


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hosts", nargs="+", default=DEFAULT_FLEET_HOSTS)
    p.add_argument("--start", default="2026-11-03T08:05:00Z")
    p.add_argument("--stop", default="2026-12-13T00:00:00Z")
    p.add_argument("--chunk-days", type=int, default=10)
    p.add_argument("--url", default=INFLUX_URL)
    p.add_argument("--org", default=INFLUX_ORG)
    p.add_argument("--bucket", default=INFLUX_BUCKET)
    p.add_argument("--token", default=None)
    p.add_argument("--token-file", type=Path, default=None)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    token = resolve_token(args.token, args.token_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {"start_utc": args.start, "stop_utc": args.stop, "freq": "5min", "hosts": {}}
    if args.workers <= 1:
        for host in args.hosts:
            h, cov = _export_one_host(
                token, args.url, args.org, args.bucket, host,
                args.start, args.stop, args.chunk_days, args.output_dir, args.skip_existing,
            )
            manifest["hosts"][h] = cov
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    _export_one_host,
                    token, args.url, args.org, args.bucket, h,
                    args.start, args.stop, args.chunk_days, args.output_dir, args.skip_existing,
                )
                for h in args.hosts
            ]
            for fut in as_completed(futs):
                h, cov = fut.result()
                manifest["hosts"][h] = cov

    m_path = args.output_dir / "fleet_5min_manifest.json"
    m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"EXPORT_5MIN_DONE total_hosts={len(manifest['hosts'])} manifest={m_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
