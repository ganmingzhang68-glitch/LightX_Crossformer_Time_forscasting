"""Generate artificial data for installation checks. No production records."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from forecast import FEATURES, MODELS, WINDOWS, TARGETS, Forecaster, verify_weights


def synthetic(size=144):
    t = np.arange(size)
    frame = pd.DataFrame(dict(zip(FEATURES, [
        t + 100, 8 + 0.2*np.sin(t/9), 75 + np.cos(t/8), t % 43 == 0, t % 32 == 0,
        np.ones(size), np.ones(size), np.zeros(size), 85 + np.sin(t/10),
        5 + 0.08*np.sin(t/14), -45 + 7*np.cos(t/9), 32 + np.cos(t/7),
    ]))).astype(float)
    frame.insert(0, "timestamp", pd.date_range("2026-11-21", periods=size, freq="10min"))
    return frame


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", choices=[*MODELS, "all"])
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--training-data", action="store_true")
    args = p.parse_args()
    verify_weights()
    print("SHA-256 OK")
    demo = synthetic()
    Path("outputs").mkdir(exist_ok=True)
    demo.to_csv("outputs/history.csv", index=False)
    if args.training_data:
        folder = Path("data/demo")
        folder.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(["train01-X450", "train02-X880", "test01-X450"]):
            data = synthetic(1100)
            data[TARGETS] += i * 0.1
            data.insert(0, "item_id", name)
            data.to_parquet(folder / f"{name}_12f_10min.parquet", index=False)
    for model in MODELS:
        if args.check in (model, "all"):
            for hours, (_, n) in WINDOWS.items():
                out = Forecaster(model, hours, args.device).predict(demo)
                assert len(out) == n and out.timestamp.iloc[-1] == (
                    demo.timestamp.iloc[-1].tz_localize("UTC") + pd.Timedelta(hours=hours))
                out.to_csv(f"outputs/{model}_{hours}h.csv", index=False)
                print(f"OK {model} {hours}h {len(out)} x 2", flush=True)
