"""Train the student with latent distillation.

    python train.py --label-set ptbxl --fraction 1 --seeds 0 1 2
"""
import argparse
import copy
import os
from itertools import chain, repeat
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evaluate import evaluate_checkpoint
from latent_distillation.config import CONFIGS
from latent_distillation.data import CropDataset, load_data
from latent_distillation.metrics import macro_auprc
from latent_distillation.model import HIDDEN, Student, predict
from latent_distillation.probe import fit_probes
from latent_distillation.targets import build_targets


def make_loader(signals, rows, batch_size, data_seed, order_seed, drop_last=True, draws=1):
    return DataLoader(CropDataset(signals, rows, data_seed, draws), batch_size=batch_size, shuffle=True,
                      drop_last=drop_last, generator=torch.Generator().manual_seed(order_seed))


def make_optimizer(parameters, lr, weight_decay, steps):
    optimizer = torch.optim.AdamW(parameters, lr=lr, betas=(0.95, 0.99), weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps, pct_start=0.3, div_factor=25, final_div_factor=1e4,
        base_momentum=0.85, max_momentum=0.95)
    return optimizer, scheduler


def update(loss, optimizer, scheduler):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()


def latent_loss(predicted, targets, blocks):
    """Sum over the target blocks of the mean squared error within each block."""
    return sum(F.mse_loss(predicted[:, block], targets[:, block]) for block in blocks)


def train_stage_a(model, data, targets, blocks, config, seed, device):
    """Regress the latent targets from one random crop of every training record, without labels."""
    pool = np.concatenate([data.rows["labeled"], data.rows["unlabeled"]])
    pool_targets = targets[pool].to(device)
    loader = make_loader(data.signals, pool, config.batch_size_a, [seed, 2], seed + 2)
    parameters = [*model.body.parameters(), *model.latent_head.parameters()]
    optimizer, scheduler = make_optimizer(parameters, config.lr_a, config.weight_decay_a, config.epochs_a * len(loader))
    model.train()
    for epoch in range(1, config.epochs_a + 1):
        total = 0.0
        for x, i in loader:
            _, predicted = model(x.to(device))
            loss = latent_loss(predicted, pool_targets[i.to(device)], blocks)
            update(loss, optimizer, scheduler)
            total += loss.detach()
        print(f"stage A  epoch {epoch:3d}/{config.epochs_a}  latent loss {total.item() / len(loader):.4f}")


@torch.no_grad()
def transplant_head(model, W, b):
    """Set the class head to the composition of the probes with the latent head."""
    A, a = model.latent_head.weight.double(), model.latent_head.bias.double()
    W, b = torch.from_numpy(W).to(A.device), torch.from_numpy(b).to(A.device)
    model.class_head.weight.copy_(W @ A)
    model.class_head.bias.copy_(W @ a + b)
    h = torch.randn(64, HIDDEN, device=A.device)
    assert torch.allclose(model.class_head(h).double(), model.latent_head(h).double() @ W.T + b, atol=1e-3, rtol=1e-4)


def train_stage_b(model, data, targets, blocks, config, seed, device):
    """Train on the labels with the latent loss kept on all records; return the weights of the best epoch."""
    labeled, unlabeled, val = data.rows["labeled"], data.rows["unlabeled"], data.rows["val"]
    labels = torch.from_numpy(data.labels[labeled]).to(device)
    targets_l, targets_u = targets[labeled].to(device), targets[unlabeled].to(device)
    loader_l = make_loader(data.signals, labeled, config.batch_size_b, seed, seed, drop_last=False)
    loader_u = make_loader(data.signals, unlabeled, config.unlabeled_ratio * config.batch_size_b, [seed, 1], seed + 1,
                           draws=2)
    batches_u = chain.from_iterable(repeat(loader_u))
    optimizer, scheduler = make_optimizer(model.parameters(), config.lr_b, config.weight_decay_b,
                                          config.epochs_b * len(loader_l))
    best, best_state = -np.inf, None
    for epoch in range(1, config.epochs_b + 1):
        model.train()
        for x_l, i in loader_l:
            x_u, j = next(batches_u)
            i, j = i.to(device), j.to(device)
            logits, predicted = model(torch.cat([x_l, x_u]).to(device))
            supervised = F.binary_cross_entropy_with_logits(logits[:len(i)], labels[i])
            latent = latent_loss(predicted, torch.cat([targets_l[i], targets_u[j]]), blocks)
            update(supervised + config.beta * latent, optimizer, scheduler)
        auprc = macro_auprc(data.labels[val], predict(model, data.signals[val], device))
        print(f"stage B  epoch {epoch:3d}/{config.epochs_b}  validation AUPRC {auprc:.2f}")
        if auprc > best:
            best, best_state = auprc, copy.deepcopy(model.state_dict())
    return best_state


def train(data, config, seed, device):
    torch.manual_seed(seed)
    targets, blocks, columns = build_targets(data, config)
    labeled = data.rows["labeled"]
    W, b = fit_probes(targets[labeled], data.labels[labeled], data.patients[labeled], columns,
                      config.probe_grid, config.probe_folds)
    targets = torch.from_numpy(targets)
    model = Student(len(data.classes), targets.shape[1], config.dropout).to(device)
    train_stage_a(model, data, targets, blocks, config, seed, device)
    transplant_head(model, W, b)
    return train_stage_b(model, data, targets, blocks, config, seed, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-set", choices=CONFIGS, required=True)
    parser.add_argument("--fraction", type=int, choices=[1, 5, 10], required=True, help="labeled records, in percent")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--run-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_data(args.label_set, args.fraction, args.data_dir)
    folder = args.run_dir / f"{args.label_set}_{args.fraction}"
    folder.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        state = train(data, CONFIGS[args.label_set], seed, device)
        path = folder / f"seed{seed}.pt"
        torch.save(state, path)
        metrics = evaluate_checkpoint(path, data, device)
        print(f"seed {seed}  test  " + "  ".join(f"{name} {value:.2f}" for name, value in metrics.items()))


if __name__ == "__main__":
    main()
