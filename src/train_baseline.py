"""
Step 1 — Train the dense CIFAR VGG-16-BN baseline (also the KD teacher).

Paper reference (Li et al. ICLR'17, Table 1): VGG-16 on CIFAR-10, 93.25% top-1, 1.5e7 params, 3.13e8 FLOPs.
Paper recipe for the baseline (from Zagoruyko 2015): ~164+ epochs of SGD. We use a shorter cosine
schedule (default 50 epochs) that fits a free-tier session; the gap is reported, not hidden.

    python -m src.train_baseline --epochs 50
    python -m src.train_baseline --quick          # CPU smoke test
"""

import argparse
import csv
import os

import torch

from .common import VGG, DeviceCIFAR10, collect_env, count_macs, count_params, evaluate, get_device, save_json, set_seed, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpt", default="checkpoints/vgg16_baseline.pt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default=None)
    ap.add_argument("--quick", action="store_true", help="tiny subset + 1 epoch smoke test")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 1
    set_seed(args.seed)
    dev = get_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    save_json(collect_env(dev, {"seed": args.seed, "args": vars(args)}), os.path.join(args.out, "env_train.json"))

    data = DeviceCIFAR10(args.data, dev, *( (2048, 1024) if args.quick else (None, None) ))
    model = VGG().to(dev)
    p_total, _ = count_params(model)
    macs, _ = count_macs(model)
    print(f"[baseline] VGG-16-BN CIFAR: params={p_total/1e6:.2f}M  MACs={macs/1e6:.1f}M  device={dev}")

    log = []
    stats = train(model, data, args.epochs, args.lr, tag="baseline", batch_size=args.batch_size, warmup_epochs=1, log_rows=log)
    acc = evaluate(model, data)
    print(f"[baseline] final test acc {acc:.2f}%  train time {stats['train_s']/60:.1f} min  {stats}")

    os.makedirs(os.path.dirname(args.ckpt) or ".", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "widths": model.widths, "acc": acc, "seed": args.seed}, args.ckpt)
    with open(os.path.join(args.out, "train_log_baseline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    save_json({"test_acc": acc, "params": p_total, "macs": macs, **stats, "epochs": args.epochs}, os.path.join(args.out, "baseline.json"))


if __name__ == "__main__":
    main()
