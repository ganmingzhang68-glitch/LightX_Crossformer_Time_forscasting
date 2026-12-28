"""Single-device dual-target prediction with a reusable loaded model."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from base_model import load_adapter, sha256
from features_12 import INPUT_FEATURES_12 as FEATURES, OUTPUT_FEATURES as TARGETS
from prepare_printing_dataset import apply_quality_rules, load_quality_rules

WINDOWS = {12: (72, 72), 24: (72, 144), 48: (144, 288)}
MODELS = ("crossformer", "chronos2")
STEP = pd.Timedelta(minutes=10)


def verify_weights(directory=None):
    count = 0
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        path = ROOT / name
        if directory is None or path.parent == directory:
            if sha256(path) != digest:
                raise ValueError(f"SHA-256 mismatch: {path}")
            count += 1
    if count != (12 if directory is None else 2):
        raise ValueError("Incomplete weights manifest")


def prepare(history, size):
    if not history.columns.is_unique:
        raise ValueError("Duplicate columns")
    frame = history[["timestamp", *FEATURES]].copy()
    if "item_id" in history and (history.item_id.isna().any() or history.item_id.nunique() != 1):
        raise ValueError("Send one device per request")
    if len(frame) < size:
        raise ValueError(f"Need {size} complete time slots")
    ts = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_localize(None)
    if ts.isna().any() or not ts.dt.floor("10min").eq(ts).all() or not ts.diff().iloc[1:].eq(STEP).all():
        raise ValueError("Expected ascending UTC times at exactly 10-minute intervals")
    frame["timestamp"] = ts
    frame[FEATURES] = frame[FEATURES].astype(float)
    if np.isinf(frame[FEATURES].to_numpy()).any():
        raise ValueError("Infinite sensor value")
    rules = load_quality_rules(ROOT / "config/plc_feature_quality_rules.json")
    frame, _ = apply_quality_rules(frame, rules)
    layer = frame["打印层"]
    if not layer.gt(0).all() or ((layer.diff() < -50) & (layer <= 0.3 * layer.shift())).any():
        raise ValueError("History must belong to one continuous printing job")
    cov = [f for f in FEATURES if f not in TARGETS]
    frame[cov] = frame[cov].ffill(limit=2)
    frame = frame.tail(size).reset_index(drop=True)
    if frame[TARGETS].isna().all().any():
        raise ValueError("Each target needs a real historical observation")
    return frame


class Forecaster:
    def __init__(self, model, hours, device="auto", checkpoint=None):
        import torch
        if model not in MODELS or hours not in WINDOWS:
            raise ValueError("Unknown model or horizon")
        self.size, self.steps = WINDOWS[hours]
        self.model = model
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        folder = Path(checkpoint) if checkpoint else ROOT / "weights" / model / f"{hours}h"
        if not checkpoint:
            verify_weights(folder)
        if model == "crossformer":
            from model import RedBlueConfig, RedBlueCrossformer
            self.scaler = json.loads((folder / "scaler.json").read_text(encoding="utf-8"))
            if self.scaler["input_features"] != FEATURES or self.scaler["targets"] != TARGETS:
                raise ValueError("Unexpected scaler feature order")
            cfg = RedBlueConfig(input_features=12, output_features=2, seq_len=self.size,
                                pred_len=self.steps, d_model=128, n_heads=4, e_layers=2,
                                d_ff=256, dropout=0.2, seg_len=6, win_size=2,
                                use_revin=True, residual_forecast=True, revin_affine=True,
                                revin_min_std=0.1, target_indices=tuple(FEATURES.index(t) for t in TARGETS))
            self.net = RedBlueCrossformer(cfg)
            self.net.load_state_dict(torch.load(folder / "best.pt", weights_only=True, map_location="cpu"))
            self.net.to(self.device).eval()
        else:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            self.net = load_adapter(folder, device)

    def predict(self, history):
        frame = prepare(history, self.size)
        times = pd.date_range(frame.timestamp.iloc[-1] + STEP, periods=self.steps, freq=STEP)
        out = pd.DataFrame({"timestamp": times.tz_localize("UTC")})
        if self.model == "crossformer":
            from train_crossformer_joint import encode_df_joint, predict_fp32_joint
            x, _, _ = encode_df_joint(frame, self.scaler)
            out[TARGETS] = predict_fp32_joint(self.net, x[None], self.scaler, self.device)[0]
        else:
            frame.insert(0, "item_id", "device")
            pred = self.net.predict_df(frame, id_column="item_id", timestamp_column="timestamp",
                                       target=TARGETS, prediction_length=self.steps,
                                       quantile_levels=[0.1, 0.5, 0.9], batch_size=32,
                                       context_length=self.size)
            pred.columns = pred.columns.map(str)
            for t in TARGETS:
                rows = pred.loc[pred.target_name == t].sort_values("timestamp")
                if not pd.DatetimeIndex(rows.timestamp).equals(times):
                    raise ValueError(f"Prediction time alignment failed: {t}")
                out[t] = rows["0.5"].to_numpy()
        if out.shape != (self.steps, 3) or not np.isfinite(out[TARGETS].to_numpy()).all():
            raise ValueError("Incomplete or non-finite forecasts")
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--hours", required=True, choices=WINDOWS, type=int)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint", type=Path, help="Custom best.pt+scaler or adapter directory")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    history = pd.read_csv(args.input, encoding="utf-8-sig")
    result = Forecaster(args.model, args.hours, args.device, args.checkpoint).predict(history)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"{len(result)} forecasts saved to {args.output}")


if __name__ == "__main__":
    main()
