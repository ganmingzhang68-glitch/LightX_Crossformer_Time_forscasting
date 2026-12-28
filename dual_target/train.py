"""Run one dual-target training job or evaluate its checkpoint on held-out devices."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from forecast import MODELS, ROOT, WINDOWS
from features_12 import TRAIN_HOSTS_ALL, ISOLATED_TEST_HOSTS, VAL_CUTOFF_UTC


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--hours", type=int, choices=WINDOWS, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data/prepared/trim2"))
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--smoke", action="store_true", help="Use one epoch or two optimizer steps")
    p.add_argument("--test", action="store_true", help="Evaluate a frozen checkpoint, no training")
    args = p.parse_args()
    folder = args.output_dir or Path("outputs") / f"{args.model}_{args.hours}h"
    if (ROOT / "weights").resolve() in [folder.resolve(), *folder.resolve().parents]:
        p.error("Choose a directory outside the shipped weights")
    if not args.test and folder.exists() and any(folder.iterdir()):
        p.error("Output directory already in use. Choose a new --output-dir")
    seq, pred = WINDOWS[args.hours]
    window = f"{seq // 6}h_to_{args.hours}h"
    manifest = json.loads((args.data_dir / "dataset_manifest.json").read_text(encoding="utf8"))
    if (manifest["train_hosts_all"] != TRAIN_HOSTS_ALL or
            manifest["isolated_test_hosts"] != ISOLATED_TEST_HOSTS or
            manifest["val_cutoff_utc"] != VAL_CUTOFF_UTC or manifest["variant"] != "trim2"):
        p.error("Run prepare_printing_dataset.py again with the configured split and use trim2")
    split = "test" if args.test else "val"
    if not manifest[f"eval_origins_{split}_summary"][window]["total"]:
        p.error(f"No {split} windows for {window}. Check dates, printing segments and coverage")
    cmd = [sys.executable, str(ROOT / "src" / f"train_{args.model}_joint.py"),
           "--data-dir", str(args.data_dir), "--feature-set", "12f", "--train-scope", "fleet",
           "--seq-len", str(seq), "--pred-len", str(pred), "--window-name", window,
           "--output-dir", str(folder)]
    if args.model == "crossformer":
        cmd.extend(["--batch-size", "128", "--epochs", "1" if args.smoke else "30"])
    else:
        cmd.extend(["--mode", "lora", "--num-steps", "2" if args.smoke else "1200",
                    "--batch-size", "16", "--grad-accum", "2",
                    "--eval-steps", "1" if args.smoke else "100"])
    if args.test:
        cmd.extend(["--eval-only", "--eval-split", "test"])
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
