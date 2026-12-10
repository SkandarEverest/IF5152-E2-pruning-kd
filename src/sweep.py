"""
Step 2 — Pruning sweep: Unstructured vs Structured (Li et al.) pruning, each fine-tuned with CE only or CE+KD.

For every configuration we record accuracy BEFORE fine-tuning (immediate damage), accuracy AFTER fine-tuning,
parameter / MAC counts (dense and non-zero), state_dict / ONNX / gzip(ONNX) sizes, ONNX initializer
zero-fraction, ONNX<->PyTorch max |diff|, ONNX Runtime CPU latency (batch 1; 1 thread and all threads),
and PyTorch GPU latency (batch 1 and 256).

Rows are appended to results/sweep.csv as soon as each run finishes, and finished runs are skipped on
restart, so a disconnected session can resume with the same command.

    python -m src.sweep                       # full sweep (needs checkpoints/vgg16_baseline.pt)
    python -m src.sweep --only pruneA         # run a subset by name prefix
    python -m src.sweep --quick               # CPU smoke test
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
import time

import torch

from .common import (
    VGG,
    DeviceCIFAR10,
    collect_env,
    conv_weight_sparsity,
    count_macs,
    count_params,
    evaluate,
    export_onnx,
    get_device,
    gzip_mb,
    onnx_initializer_zero_frac,
    onnx_max_abs_diff,
    ort_latency,
    save_json,
    set_seed,
    state_dict_mb,
    torch_gpu_latency,
    train,
)
from .prune import PRUNED_A_RATIOS, finalize_unstructured, structured_filter_prune, unstructured_l1_global

FIELDS = [
    "run", "config", "kind", "criterion", "target", "ft", "ft_epochs",
    "acc_noft", "acc",
    "params", "params_nnz", "macs", "macs_nnz", "conv_sparsity_pct",
    "state_dict_mb", "onnx_mb", "onnx_gzip_mb", "onnx_zero_pct", "onnx_max_abs_diff",
    "ort1_mean_ms", "ort1_p50_ms", "ort1_p95_ms",
    "ortN_mean_ms", "ortN_p50_ms", "ortN_p95_ms", "ortN_threads",
    "gpu_b1_mean_ms", "gpu_b256_mean_ms",
    "train_s", "peak_mem_mb", "widths",
]


def build_configs() -> list[dict]:
    cfgs = [{"config": "dense", "kind": "dense", "criterion": "-", "target": 0.0, "fts": ["none"]}]
    # 1) Paper replication target: VGG-16-pruned-A (Li et al. Table 1/2)
    cfgs.append({"config": "pruneA", "kind": "structured", "criterion": "l1", "ratios": PRUNED_A_RATIOS,
                 "target": None, "fts": ["ce", "kd"]})
    # 2) Unstructured global-L1 sparsity sweep
    for s in (0.3, 0.5, 0.7, 0.9):
        cfgs.append({"config": f"unstr{int(s*100)}", "kind": "unstructured", "criterion": "l1",
                     "amount": s, "target": s, "fts": ["ce", "kd"]})
    # 3) Structured uniform filter-pruning sweep (same ratio in every conv layer)
    for r in (0.25, 0.5, 0.75):
        cfgs.append({"config": f"struct{int(r*100)}", "kind": "structured", "criterion": "l1",
                     "ratios": [r] * 13, "target": r, "fts": ["ce", "kd"]})
    # 4) Criterion ablation at 50% uniform (Li et al. compare L1 vs random; lab script uses BN-gamma)
    for crit in ("bn_gamma", "random"):
        cfgs.append({"config": f"struct50_{crit}", "kind": "structured", "criterion": crit,
                     "ratios": [0.5] * 13, "target": 0.5, "fts": ["ce"]})
    return cfgs


def measure(model: torch.nn.Module, name: str, dev, data: DeviceCIFAR10, args) -> dict:
    p_total, p_nnz = count_params(model)
    macs, macs_nnz = count_macs(model.to(dev))
    row = {
        "params": p_total, "params_nnz": p_nnz, "macs": macs, "macs_nnz": macs_nnz,
        "conv_sparsity_pct": round(conv_weight_sparsity(model), 3),
        "state_dict_mb": round(state_dict_mb(model), 3),
        "widths": "-".join(str(w) for w in model.widths),
    }
    g1 = torch_gpu_latency(model, dev, 1, args.warmup, args.iters)
    g256 = torch_gpu_latency(model, dev, 256, max(3, args.warmup // 2), max(10, args.iters // 4))
    row["gpu_b1_mean_ms"] = round(g1["mean_ms"], 4) if g1 else None
    row["gpu_b256_mean_ms"] = round(g256["mean_ms"], 4) if g256 else None

    path = os.path.join(args.onnx_dir, f"{name}.onnx")
    export_onnx(model, path)
    row["onnx_mb"] = round(os.path.getsize(path) / 1024**2, 3)
    row["onnx_gzip_mb"] = round(gzip_mb(path), 3)
    row["onnx_zero_pct"] = round(onnx_initializer_zero_frac(path), 3)
    row["onnx_max_abs_diff"] = onnx_max_abs_diff(model, path, data.sample_test_batch(8))
    r1 = ort_latency(path, 1, args.warmup, args.iters)
    nthr = os.cpu_count() or 1
    rN = ort_latency(path, nthr, args.warmup, args.iters)
    row.update({f"ort1_{k}": round(v, 4) for k, v in r1.items()})
    row.update({f"ortN_{k}": round(v, 4) for k, v in rN.items()})
    row["ortN_threads"] = nthr
    if not (args.keep_onnx or name == "dense"):
        os.remove(path)
    model.to(dev)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/vgg16_baseline.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--onnx-dir", default="checkpoints/onnx")
    ap.add_argument("--ft-epochs", type=int, default=10)
    ap.add_argument("--ft-lr", type=float, default=0.01)
    ap.add_argument("--kd-T", type=float, default=4.0)
    ap.add_argument("--kd-alpha", type=float, default=0.7)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default=None, help="comma-separated config-name prefixes to run")
    ap.add_argument("--keep-onnx", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.ft_epochs, args.warmup, args.iters = 1, 2, 5

    set_seed(args.seed)
    dev = get_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    save_json(collect_env(dev, {"seed": args.seed, "args": vars(args)}), os.path.join(args.out, "env_sweep.json"))
    data = DeviceCIFAR10(args.data, dev, *((2048, 1024) if args.quick else (None, None)))

    ck = torch.load(args.ckpt, map_location="cpu")
    teacher = VGG(ck["widths"])
    teacher.load_state_dict(ck["state_dict"])
    teacher.to(dev).eval()
    base_acc = evaluate(teacher, data)
    print(f"[sweep] loaded baseline/teacher: test acc {base_acc:.2f}%  (ckpt says {ck.get('acc')})")

    csv_path = os.path.join(args.out, "sweep.csv")
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            done = {r["run"] for r in csv.DictReader(f)}
        print(f"[sweep] resuming; {len(done)} runs already in {csv_path}")
    else:
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    log_path = os.path.join(args.out, "train_log_sweep.csv")

    only = [s.strip() for s in args.only.split(",")] if args.only else None
    t_sweep = time.time()
    for cfg in build_configs():
        if only and not any(cfg["config"].startswith(p) for p in only):
            continue
        todo = [ft for ft in cfg["fts"] if f"{cfg['config']}_{ft}" not in done]
        if not todo:
            continue

        # Prune once per config (deterministic), evaluate the immediate damage.
        set_seed(args.seed)
        if cfg["kind"] == "dense":
            pruned = copy.deepcopy(teacher)
        elif cfg["kind"] == "unstructured":
            pruned = unstructured_l1_global(teacher, cfg["amount"]).to(dev)
        else:
            pruned = structured_filter_prune(teacher, cfg["ratios"], cfg["criterion"], seed=args.seed).to(dev)
        acc_noft = evaluate(pruned, data)
        print(f"\n[sweep] === {cfg['config']} ({cfg['kind']}, {cfg['criterion']}) — acc before fine-tune: {acc_noft:.2f}%")

        for ft in todo:
            name = f"{cfg['config']}_{ft}"
            set_seed(args.seed)
            model = copy.deepcopy(pruned)
            stats = {}
            log_rows: list = []
            if ft != "none":
                stats = train(model, data, args.ft_epochs, args.ft_lr, tag=name,
                              teacher=teacher if ft == "kd" else None, T=args.kd_T, alpha=args.kd_alpha,
                              log_rows=log_rows)
            if cfg["kind"] == "unstructured":
                finalize_unstructured(model)
            acc = evaluate(model, data)
            row = {
                "run": name, "config": cfg["config"], "kind": cfg["kind"], "criterion": cfg["criterion"],
                "target": cfg["target"], "ft": ft, "ft_epochs": 0 if ft == "none" else args.ft_epochs,
                "acc_noft": round(acc_noft, 2), "acc": round(acc, 2),
                "train_s": round(stats.get("train_s", 0.0), 1),
                "peak_mem_mb": round(stats["peak_mem_mb"], 1) if "peak_mem_mb" in stats else None,
            }
            row.update(measure(model, name, dev, data, args))
            with open(csv_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
            if log_rows:
                new = not os.path.exists(log_path)
                with open(log_path, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
                    if new:
                        w.writeheader()
                    w.writerows(log_rows)
            print(f"[sweep] {name}: acc {acc:.2f}%  params {row['params']/1e6:.2f}M (nnz {row['params_nnz']/1e6:.2f}M)  "
                  f"MACs {row['macs']/1e6:.1f}M (nnz {row['macs_nnz']/1e6:.1f}M)  ONNX {row['onnx_mb']:.1f}MB "
                  f"(gz {row['onnx_gzip_mb']:.1f})  ORT-1T {row['ort1_mean_ms']:.2f}ms  ORT-{row['ortN_threads']}T "
                  f"{row['ortN_mean_ms']:.2f}ms  GPU-b256 {row['gpu_b256_mean_ms']}ms  |diff| {row['onnx_max_abs_diff']:.2e}",
                  flush=True)
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        print(f"[sweep] elapsed {(time.time() - t_sweep)/60:.1f} min")


if __name__ == "__main__":
    main()
