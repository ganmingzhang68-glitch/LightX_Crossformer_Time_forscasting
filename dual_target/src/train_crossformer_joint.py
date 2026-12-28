#!/usr/bin/env python3
"""打印态 12f 双目标联合预测 Crossformer（同时输出 H13压差 与 洁净室压力）。

核心防坑（解决实测 1,013× Loss 量级失衡）：
- 单目标验证集标准化 Huber Loss 中 H13≈0.000139、洁净室≈0.140881。
- 仅在训练滑窗上统计两个目标相对各自上下文最后真实观测值的平均绝对增量：
    delta_scale[t] = max(mean(|y_tr[..., t] - p0_tr[:, None, t]|), 1e-4)
  并将 delta_scale 存入 scaler.json。
- 训练与早停验证 Loss 均计算归一化残差 `(pred - target) / delta_scale` 的 masked Huber Loss，
  对两个目标严格 1:1 等权平均：`0.5 * loss_h13 + 0.5 * loss_cr`。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
from eval_metrics import load_origin_arrays, save_eval_bundle  # noqa: E402
from features_12 import (  # noqa: E402
    FEATURE_SETS,
    ISOLATED_TEST_HOSTS,
    OUTPUT_FEATURES,
    TRAIN_SCOPES,
    VAL_CUTOFF_UTC,
    observed_col_name,
)
from model import RedBlueConfig, RedBlueCrossformer  # noqa: E402

TARGET_TAGS = {
    "H13压差(mBar)": "h13",
    "洁净室压力(mBar)": "cr",
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_scaler_joint_train_only(
    dfs: list[pd.DataFrame],
    input_features: list[str],
    targets: list[str],
) -> dict:
    xs, ys = [], []
    for df in dfs:
        rx = df[input_features].to_numpy(np.float64).copy()
        ry = df[targets].to_numpy(np.float64).copy()
        for ti, t in enumerate(targets):
            oc = observed_col_name(t)
            if oc in df.columns:
                unobs = ~df[oc].astype(bool).to_numpy()
                ry[unobs, ti] = np.nan
                if t in input_features:
                    rx[unobs, input_features.index(t)] = np.nan
        xs.append(rx)
        ys.append(ry)
    ax = np.concatenate(xs, axis=0)
    ay = np.concatenate(ys, axis=0)
    im = np.nan_to_num(np.nanmean(ax, axis=0), nan=0.0)
    ist = np.nan_to_num(np.nanstd(ax, axis=0), nan=1.0)
    tm = np.nan_to_num(np.nanmean(ay, axis=0), nan=0.0)
    tst = np.nan_to_num(np.nanstd(ay, axis=0), nan=1.0)
    ist[ist < 1e-6] = 1.0
    tst[tst < 1e-6] = 1.0
    return {
        "input_features": list(input_features),
        "targets": list(targets),
        "input_mean": im.tolist(),
        "input_std": ist.tolist(),
        "target_mean": tm.tolist(),
        "target_std": tst.tolist(),
    }


def encode_df_joint(df: pd.DataFrame, scaler: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    in_f = scaler["input_features"]
    targets = scaler["targets"]
    im = np.asarray(scaler["input_mean"], dtype=np.float32)
    ist = np.asarray(scaler["input_std"], dtype=np.float32)
    tm = np.asarray(scaler["target_mean"], dtype=np.float32)
    tst = np.asarray(scaler["target_std"], dtype=np.float32)

    rx = df[in_f].to_numpy(np.float32).copy()
    ry = df[targets].to_numpy(np.float32).copy()
    xm = ~np.isnan(rx)
    ym = ~np.isnan(ry)
    for ti, t in enumerate(targets):
        oc = observed_col_name(t)
        if oc in df.columns:
            obs = df[oc].astype(bool).to_numpy()
            ym[:, ti] &= obs
            if t in in_f:
                xm[:, in_f.index(t)] &= obs

    x = (rx - im) / ist
    y = (ry - tm) / tst
    x = np.where(xm, np.nan_to_num(x, nan=0.0), 0.0).astype(np.float32)
    y = np.where(ym, np.nan_to_num(y, nan=0.0), 0.0).astype(np.float32)
    return np.concatenate([x, xm.astype(np.float32)], axis=1), y, ym.astype(np.float32)


def compute_delta_scales(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    m_tr: np.ndarray,
    target_indices: list[int],
    n_biz: int,
    min_scale: float = 1e-4,
) -> np.ndarray:
    """仅在训练集滑窗上统计各目标相对上下文末次真实观测值的平均绝对增量（标准化空间）。"""
    scales = []
    seq_len = x_tr.shape[1]
    idx_grid = np.arange(seq_len, dtype=np.int64)[None, :]
    for k, ti in enumerate(target_indices):
        vals = x_tr[:, :, ti]           # [N, L]
        masks = x_tr[:, :, n_biz + ti] > 0.5
        last_pos = np.where(masks, idx_grid, -1).max(axis=1)  # [N]
        p0 = vals[np.arange(len(x_tr)), np.clip(last_pos, 0, seq_len - 1)]  # [N]
        mk = m_tr[:, :, k] > 0.5
        diffs = np.abs(y_tr[:, :, k] - p0[:, None])[mk]
        s = float(diffs.mean()) if len(diffs) > 0 else 1.0
        scales.append(max(s, min_scale))
    return np.asarray(scales, dtype=np.float32)


def build_train_windows_joint(
    data_dir: Path,
    train_hosts: list[str],
    cutoff_ts: pd.Timestamp,
    seq_len: int,
    pred_len: int,
    stride: int,
    scaler: dict,
    min_obs_rate: float = 0.90,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    in_f = scaler["input_features"]
    targets = scaler["targets"]
    t_idx = [in_f.index(t) for t in targets]
    n_biz = len(in_f)
    total_len = seq_len + pred_len

    xs, ys, ms = [], [], []
    for h in train_hosts:
        df = pd.read_parquet(data_dir / f"{h}_printing_12f_10min.parquet")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        for _, grp in df.groupby("segment_id", sort=False):
            grp = grp.sort_values("timestamp").reset_index(drop=True)
            if len(grp) < total_len:
                continue
            ts_arr = grp["timestamp"].to_numpy()
            x_enc, y_enc, y_mask = encode_df_joint(grp, scaler)
            for st in range(0, len(grp) - total_len + 1, stride):
                if pd.Timestamp(ts_arr[st + total_len - 1]) > cutoff_ts:
                    break
                ok = True
                for k, ti in enumerate(t_idx):
                    ctx_m = x_enc[st : st + seq_len, n_biz + ti] > 0.5
                    fut_m = y_mask[st + seq_len : st + total_len, k] > 0.5
                    if not ctx_m.any() or float(fut_m.mean()) < min_obs_rate:
                        ok = False
                        break
                if not ok:
                    continue
                xs.append(x_enc[st : st + seq_len])
                ys.append(y_enc[st + seq_len : st + total_len])
                ms.append(y_mask[st + seq_len : st + total_len])
    return np.stack(xs), np.stack(ys), np.stack(ms)


def build_eval_x_from_origins_joint(
    data_dir: Path,
    origins: list[dict],
    scaler: dict,
) -> np.ndarray:
    cache: dict[tuple[str, str], np.ndarray] = {}
    for h in sorted(set(o["host"] for o in origins)):
        df = pd.read_parquet(data_dir / f"{h}_printing_12f_10min.parquet")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        for seg_id, grp in df.groupby("segment_id", sort=False):
            grp = grp.sort_values("timestamp").reset_index(drop=True)
            x_enc, _, _ = encode_df_joint(grp, scaler)
            cache[(h, str(seg_id))] = x_enc

    seq_len = int(origins[0]["seq_len"])
    xs = [cache[(o["host"], o["segment_id"])][int(o["start_idx"]) : int(o["start_idx"]) + seq_len] for o in origins]
    return np.stack(xs).astype(np.float32)


def balanced_dual_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    delta_scale: torch.Tensor,
    delta: float = 1.0,
) -> tuple[torch.Tensor, list[tuple[float, float]]]:
    """按各目标训练集增量尺度归一化后计算 1:1 等权 masked Huber Loss。

    返回:
        total_loss: 标量均值 Loss = mean_t(loss_t)
        per_target: 每个目标的 (loss_sum, count) 用于全局精确统计
    """
    n_t = pred.shape[-1]
    losses = []
    stats = []
    for k in range(n_t):
        sc = delta_scale[k].clamp_min(1e-4)
        pk = pred[..., k] / sc
        tk = target[..., k] / sc
        mk = mask[..., k]
        diff = F.huber_loss(pk, tk, reduction="none", delta=delta)
        lsum = (diff * mk).sum()
        cnt = mk.sum()
        if cnt > 0:
            losses.append(lsum / cnt)
        stats.append((float(lsum.detach().item()), float(cnt.detach().item())))
    total = torch.stack(losses).mean() if losses else pred.sum() * 0.0
    return total, stats


@torch.no_grad()
def predict_fp32_joint(
    model: nn.Module,
    x_eval: np.ndarray,
    scaler: dict,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    tm = np.asarray(scaler["target_mean"], dtype=np.float32)
    tst = np.asarray(scaler["target_std"], dtype=np.float32)
    preds = []
    for i in range(0, len(x_eval), batch_size):
        xb = torch.from_numpy(x_eval[i : i + batch_size]).to(device)
        yb = model(xb).float().cpu().numpy()  # [B, H, 2]
        preds.append(yb * tst[None, None, :] + tm[None, None, :])
    return np.concatenate(preds, axis=0).astype(np.float32)


def eval_and_save_dual(
    out_dir: Path,
    split_prefix: str,
    data_dir: Path,
    origins: list[dict],
    y_pred_all: np.ndarray,
    in_features: list[str],
    targets: list[str],
    extra_meta: dict,
) -> dict:
    bkey = "48h" if int(origins[0]["pred_len"]) >= 288 else ("24h" if int(origins[0]["pred_len"]) >= 144 else "12h")
    summary = {"split": split_prefix, "bkey": bkey, "targets": {}}
    for k, target_name in enumerate(targets):
        tag = TARGET_TAGS[target_name]
        _, y_true, valid, p0 = load_origin_arrays(data_dir, origins, target_name, in_features)
        rep = save_eval_bundle(
            out_dir,
            f"{split_prefix}_{tag}",
            origins,
            y_true,
            y_pred_all[:, :, k],
            valid,
            p0,
            target_name,
            meta=extra_meta | {"target_index": k, "target_tag": tag},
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
    p.add_argument("--feature-set", choices=list(FEATURE_SETS.keys()), default="12f")
    p.add_argument("--train-scope", choices=list(TRAIN_SCOPES.keys()), default="fleet")
    p.add_argument("--seq-len", type=int, default=72)
    p.add_argument("--pred-len", type=int, default=144)
    p.add_argument("--window-name", default="12h_to_24h")
    p.add_argument("--stride", type=int, default=6)
    p.add_argument("--cutoff-utc", default=VAL_CUTOFF_UTC)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--e-layers", type=int, default=2)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--seg-len", type=int, default=6)
    p.add_argument("--win-size", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--revin-min-std", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20261225)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--eval-split", choices=["val", "test"], default="val")
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    in_features = FEATURE_SETS[args.feature_set]
    targets = list(OUTPUT_FEATURES)
    target_indices = [in_features.index(t) for t in targets]
    train_hosts = TRAIN_SCOPES[args.train_scope]
    leaked = sorted(set(train_hosts).intersection(ISOLATED_TEST_HOSTS))
    if leaked:
        raise SystemExit(f"严禁隔离盲测机进入训练: {leaked}")

    cfg = RedBlueConfig(
        input_features=len(in_features),
        output_features=len(targets),
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        e_layers=args.e_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        seg_len=args.seg_len,
        win_size=args.win_size,
        use_revin=True,
        residual_forecast=True,
        revin_affine=True,
        revin_min_std=args.revin_min_std,
        target_indices=tuple(target_indices),
    )

    if args.eval_only:
        scaler = json.loads((args.output_dir / "scaler.json").read_text(encoding="utf-8"))
        model = RedBlueCrossformer(cfg).to(device)
        model.load_state_dict(torch.load(args.output_dir / "best.pt", map_location=device, weights_only=True))
        origins = json.loads((args.data_dir / f"eval_origins_{args.eval_split}.json").read_text(encoding="utf-8"))[args.window_name]
        x_eval = build_eval_x_from_origins_joint(args.data_dir, origins, scaler)
        y_pred = predict_fp32_joint(model, x_eval, scaler, device)
        summary = eval_and_save_dual(
            args.output_dir, args.eval_split, args.data_dir, origins, y_pred, in_features, targets,
            {"model": "Crossformer_joint", "train_scope": args.train_scope, "feature_set": args.feature_set, "window_name": args.window_name},
        )
        print(
            f"[CF-JOINT eval {args.eval_split}] "
            + json.dumps(summary["targets"], ensure_ascii=False),
            flush=True,
        )
        return 0

    cutoff_ts = pd.Timestamp(args.cutoff_utc)
    scaler_dfs = []
    for h in train_hosts:
        df = pd.read_parquet(args.data_dir / f"{h}_printing_12f_10min.parquet")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        sub = df[df["timestamp"] <= cutoff_ts]
        if len(sub):
            scaler_dfs.append(sub)
    scaler = fit_scaler_joint_train_only(scaler_dfs, in_features, targets)

    x_tr, y_tr, m_tr = build_train_windows_joint(
        args.data_dir, train_hosts, cutoff_ts, args.seq_len, args.pred_len, args.stride, scaler
    )
    delta_scales = compute_delta_scales(x_tr, y_tr, m_tr, target_indices, len(in_features))
    scaler["delta_scale"] = delta_scales.tolist()
    (args.output_dir / "scaler.json").write_text(json.dumps(scaler, ensure_ascii=False, indent=2), encoding="utf-8")

    val_origins = json.loads((args.data_dir / "eval_origins_val.json").read_text(encoding="utf-8"))[args.window_name]
    val_sel_idx = [i for i, o in enumerate(val_origins) if o["host"] in train_hosts]
    x_val_all = build_eval_x_from_origins_joint(args.data_dir, val_origins, scaler)

    tm = np.asarray(scaler["target_mean"], dtype=np.float32)
    tst = np.asarray(scaler["target_std"], dtype=np.float32)
    y_val_sel_list, m_val_sel_list = [], []
    for k, target_name in enumerate(targets):
        _, yt_all, vm_all, _ = load_origin_arrays(args.data_dir, val_origins, target_name, in_features)
        ys_k = np.where(vm_all[val_sel_idx], (yt_all[val_sel_idx] - tm[k]) / tst[k], 0.0).astype(np.float32)
        y_val_sel_list.append(ys_k)
        m_val_sel_list.append(vm_all[val_sel_idx].astype(np.float32))
    y_val_sel_std = np.stack(y_val_sel_list, axis=-1)
    m_val_sel = np.stack(m_val_sel_list, axis=-1)
    x_val_sel = x_val_all[val_sel_idx]

    print(
        f"[CF-JOINT] scope={args.train_scope} feat={args.feature_set} win={args.window_name} "
        f"train_wins={len(x_tr)} val_sel={len(x_val_sel)} delta_scale={[round(float(s), 5) for s in delta_scales]}",
        flush=True,
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr), torch.from_numpy(m_tr)),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    model = RedBlueCrossformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    delta_scale_t = torch.from_numpy(delta_scales).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_sums = [0.0, 0.0]
        tr_cnts = [0.0, 0.0]
        for xb, yb, mb in train_loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred = model(xb)
                loss, stats = balanced_dual_huber_loss(pred, yb, mb, delta_scale_t, delta=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for k in range(2):
                tr_sums[k] += stats[k][0]
                tr_cnts[k] += stats[k][1]
        scheduler.step()
        tr_losses = [tr_sums[k] / max(tr_cnts[k], 1.0) for k in range(2)]
        tr_total = 0.5 * (tr_losses[0] + tr_losses[1])

        model.eval()
        va_sums = [0.0, 0.0]
        va_cnts = [0.0, 0.0]
        with torch.no_grad():
            for i in range(0, len(x_val_sel), 64):
                xb = torch.from_numpy(x_val_sel[i : i + 64]).to(device)
                yb = torch.from_numpy(y_val_sel_std[i : i + 64]).to(device)
                mb = torch.from_numpy(m_val_sel[i : i + 64]).to(device)
                pred = model(xb)
                _, stats = balanced_dual_huber_loss(pred, yb, mb, delta_scale_t, delta=1.0)
                for k in range(2):
                    va_sums[k] += stats[k][0]
                    va_cnts[k] += stats[k][1]
        va_losses = [va_sums[k] / max(va_cnts[k], 1.0) for k in range(2)]
        va_total = 0.5 * (va_losses[0] + va_losses[1])

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_total, 6),
            "train_h13": round(tr_losses[0], 6),
            "train_cr": round(tr_losses[1], 6),
            "val_loss": round(va_total, 6),
            "val_h13": round(va_losses[0], 6),
            "val_cr": round(va_losses[1], 6),
        })
        if va_total < best_val - 1e-6:
            best_val = va_total
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), args.output_dir / "best.pt")
        else:
            bad_epochs += 1

        if epoch == 1 or epoch % 5 == 0 or bad_epochs == 0:
            print(
                f"  ep {epoch:02d}/{args.epochs} tr={tr_total:.4f}({tr_losses[0]:.4f}/{tr_losses[1]:.4f}) "
                f"va={va_total:.4f}({va_losses[0]:.4f}/{va_losses[1]:.4f}) best={best_val:.4f}@{best_epoch}",
                flush=True,
            )
        if bad_epochs >= args.patience:
            print(f"  早停于 epoch {epoch} (最佳 epoch {best_epoch})", flush=True)
            break

    elapsed = round(time.time() - t_start, 2)
    peak_mb = round(torch.cuda.max_memory_allocated() / 1024**2, 1) if device.type == "cuda" else 0.0

    model.load_state_dict(torch.load(args.output_dir / "best.pt", map_location=device, weights_only=True))
    y_pred_val = predict_fp32_joint(model, x_val_all, scaler, device)
    meta = {
        "model": "Crossformer_joint",
        "train_scope": args.train_scope,
        "feature_set": args.feature_set,
        "window_name": args.window_name,
        "delta_scale": delta_scales.tolist(),
        "n_params": n_params,
        "train_windows": int(len(x_tr)),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val, 6),
        "epochs_run": len(history),
        "elapsed_sec": elapsed,
        "peak_vram_mb": peak_mb,
        "history": history,
    }
    summary = eval_and_save_dual(args.output_dir, "val", args.data_dir, val_origins, y_pred_val, in_features, targets, meta)
    print(
        f"[CF-JOINT DONE] elapsed={elapsed}s vram={peak_mb}MB best_ep={best_epoch} | "
        + json.dumps(summary["targets"], ensure_ascii=False),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
