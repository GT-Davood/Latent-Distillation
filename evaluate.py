"""Evaluate trained students on the test set.

    python evaluate.py --label-set ptbxl --fraction 1
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from latent_distillation.config import CONFIGS
from latent_distillation.data import load_data
from latent_distillation.metrics import best_thresholds, evaluate
from latent_distillation.model import Student, predict


def evaluate_checkpoint(path, data, device):
    """Test metrics of one checkpoint; the thresholds of F1 and exact match are chosen on the validation set."""
    state = torch.load(path, map_location=device, weights_only=True)
    n_classes, n_targets = len(state["class_head.bias"]), len(state["latent_head.bias"])
    model = Student(n_classes, n_targets, dropout=0.0).to(device)
    model.load_state_dict(state)
    val, test = data.rows["val"], data.rows["test"]
    thresholds = best_thresholds(data.labels[val], predict(model, data.signals[val], device))
    return evaluate(data.labels[test], predict(model, data.signals[test], device), thresholds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-set", choices=CONFIGS, required=True)
    parser.add_argument("--fraction", type=int, choices=[1, 5, 10], required=True, help="labeled records, in percent")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--run-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_data(args.label_set, args.fraction, args.data_dir)
    folder = args.run_dir / f"{args.label_set}_{args.fraction}"
    results = []
    for path in sorted(folder.glob("seed*.pt")):
        results.append(evaluate_checkpoint(path, data, device))
        print(path.stem, "  ".join(f"{name} {value:.2f}" for name, value in results[-1].items()))
    if not results:
        raise SystemExit(f"no checkpoint in {folder}")
    if len(results) > 1:
        for name in results[0]:
            values = [r[name] for r in results]
            print(f"{name:12s} {np.mean(values):.2f} ± {np.std(values, ddof=1):.2f}")


if __name__ == "__main__":
    main()
