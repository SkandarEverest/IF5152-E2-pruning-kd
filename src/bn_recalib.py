"""
Step 5 (root-cause diagnostic) — Why does pruning collapse accuracy BEFORE fine-tuning?

Hypothesis A (stale BN statistics): pruning removes channels whose post-ReLU outputs have non-zero mean, so every
downstream BatchNorm normalizes with running_mean / running_var measured on the *unpruned* network. The error
compounds layer by layer. If A holds, re-estimating the BN statistics on a few thousand training images
(forward passes only: no gradients, no weight changes) should restore most of the accuracy.

Hypothesis B (information loss): the removed filters/weights carried information that only retraining can recover.
Then recalibration will not help.

For each pruned model we report accuracy (i) as pruned, (ii) after BN recalibration with N in {500, 2000, 10000}
un-augmented training images. The dense model is a control: recalibration should leave it unchanged.

    python -m src.bn_recalib                       # finds checkpoints/vgg16_baseline.pt or /kaggle/input/**/vgg16_baseline.pt
    python -m src.bn_recalib --ckpt path/to/vgg16_baseline.pt
"""

from __future__ import annotations

import argparse
import copy
import csv
import glob
import os
import time

import torch
import torch.nn as nn

from .common import VGG, DeviceCIFAR10, collect_env, evaluate, get_device, save_json, set_seed
from .prune import PRUNED_A_RATIOS, finalize_unstructured, structured_filter_prune, unstructured_l1_global

CONFIGS = [
    ("dense", "dense", "-", None),
    ("pruneA", "structured", "l1", PRUNED_A_RATIOS),
    ("struct25", "structured", "l1", [0.25] * 13),
    ("struct50", "structured", "l1", [0.5] * 13),
    ("struct75", "structured", "l1", [0.75] * 13),
    ("struct50_bn_gamma", "structured", "bn_gamma", [0.5] * 13),
    ("struct50_random", "structured", "random", [0.5] * 13),
    ("unstr70", "unstructured", "l1", 0.7),
    ("unstr90", "unstructured", "l1", 0.9),
]


def find_ckpt(explicit: str | None) -> str | None:
    cands = [explicit] if explicit else []
    cands += ["checkpoints/vgg16_baseline.pt"] + sorted(glob.glob("/kaggle/input/**/vgg16_baseline.pt", recursive=True))
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


@torch.no_grad()
def recalibrate_bn(model: nn.Module, data: DeviceCIFAR10, n_images: int, bs: int = 500) -> nn.Module:
    """Reset every BN layer's running stats and re-estimate them as a cumulative average (momentum=None)
    over the first n_images training images (no augmentation). Weights are untouched; no gradients."""
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.reset_running_stats()
            mod.momentum = None
    m.train()
    n = min(n_images, data.n_train)
    for k in range(0, n, bs):
        m(data.x_train[k : min(k + bs, n)])
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-calib", default="500,2000,10000")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = get_device(args.device)
    ckpt = find_ckpt(args.ckpt)
    if ckpt is None:
        raise SystemExit(
            "Baseline checkpoint not found. On Kaggle: Add Input -> Your Work -> (the notebook that ran the sweep), "
            "so that /kaggle/input/<...>/checkpoints/vgg16_baseline.pt exists, or pass --ckpt."
        )
    print(f"[bn_recalib] using checkpoint {ckpt}")
    n_calib = [int(x) for x in args.n_calib.split(",")]
    if args.quick:
        n_calib = [256]
    os.makedirs(args.out, exist_ok=True)
    save_json(collect_env(dev, {"seed": args.seed, "ckpt": ckpt, "args": vars(args)}), os.path.join(args.out, "env_bn_recalib.json"))

    data = DeviceCIFAR10(args.data, dev, *((2048, 1024) if args.quick else (None, None)))
    ck = torch.load(ckpt, map_location="cpu")
    base = VGG(ck["widths"])
    base.load_state_dict(ck["state_dict"])
    base.to(dev).eval()
    base_acc = evaluate(base, data)
    print(f"[bn_recalib] baseline acc {base_acc:.2f}% (checkpoint says {ck.get('acc')})")

    rows = []
    t0 = time.time()
    for name, kind, crit, spec in CONFIGS:
        set_seed(args.seed)
        if kind == "dense":
            model = copy.deepcopy(base)
        elif kind == "unstructured":
            model = finalize_unstructured(unstructured_l1_global(base, spec)).to(dev)
        else:
            model = structured_filter_prune(base, spec, crit, seed=args.seed).to(dev)
        acc0 = evaluate(model, data)
        row = {"config": name, "kind": kind, "criterion": crit, "acc_pruned": round(acc0, 2)}
        for n in n_calib:
            row[f"acc_recal_{n}"] = round(evaluate(recalibrate_bn(model, data, n), data), 2)
        rows.append(row)
        print(f"[bn_recalib] {name:20s} pruned {acc0:6.2f}%  ->  " +
              "  ".join(f"recal@{n}: {row[f'acc_recal_{n}']:6.2f}%" for n in n_calib), flush=True)
    path = os.path.join(args.out, "bn_recalib.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[bn_recalib] wrote {path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
