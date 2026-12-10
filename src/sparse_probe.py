"""
Step 3 — Root-cause probe: at what sparsity does a *sparse* kernel actually beat the *dense* one?

A 3x3 convolution at inference is (via im2col) a GEMM:  Y[Cout, H*W] = W[Cout, Cin*9] @ X[Cin*9, H*W].
Unstructured pruning zeroes entries of W but the deployed graph (PyTorch eager / ONNX Runtime) still calls
the dense GEMM/conv kernel, so it does the same work. Here we time, for real VGG-16 CIFAR layer shapes at
batch 1, the dense GEMM against a CSR sparse-dense GEMM (torch.sparse, MKL on CPU / cuSPARSE on GPU) as the
weight sparsity grows. The crossover point is the sparsity a deployment would need *plus* a sparse runtime.

    python -m src.sparse_probe
"""

import argparse
import csv
import os

import torch

from .common import benchmark, collect_env, get_device, save_json

# (name, Cout, Cin, H*W) for representative VGG-16 CIFAR layers at batch 1
LAYERS = [
    ("conv3_x 256x256 @8x8", 256, 256, 8 * 8),
    ("conv4_x 512x512 @4x4", 512, 512, 4 * 4),
    ("conv2_x 128x128 @16x16", 128, 128, 16 * 16),
]
SPARSITIES = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]


def probe(device: torch.device, warmup: int, iters: int) -> list[dict]:
    rows = []
    g = torch.Generator().manual_seed(0)
    sync = (lambda: torch.cuda.synchronize()) if device.type == "cuda" else None
    for name, cout, cin, hw in LAYERS:
        X = torch.randn(cin * 9, hw, generator=g).to(device)
        for s in SPARSITIES:
            W = torch.randn(cout, cin * 9, generator=g)
            W[torch.rand(W.shape, generator=g) < s] = 0.0
            Wd = W.to(device)
            Ws = W.to_sparse_csr().to(device)
            dense = benchmark(lambda: torch.mm(Wd, X), warmup, iters, sync)
            sparse = benchmark(lambda: Ws @ X, warmup, iters, sync)  # CSR @ strided -> strided
            assert torch.allclose(Wd @ X, Ws @ X, atol=1e-3, rtol=1e-3), "sparse result mismatch"
            rows.append({
                "device": device.type, "layer": name, "sparsity": s,
                "dense_ms": round(dense["p50_ms"], 5), "sparse_csr_ms": round(sparse["p50_ms"], 5),
                "speedup_sparse_over_dense": round(dense["p50_ms"] / sparse["p50_ms"], 3),
                "dense_bytes": W.numel() * 4,
                "csr_bytes": Ws.values().numel() * 4 + Ws.col_indices().numel() * 8 + Ws.crow_indices().numel() * 8,
            })
            r = rows[-1]
            print(f"  [{device.type}] {name:24s} sparsity {s:4.2f}: dense {r['dense_ms']:.4f} ms  "
                  f"CSR {r['sparse_csr_ms']:.4f} ms  speedup x{r['speedup_sparse_over_dense']:.2f}  "
                  f"bytes dense/CSR {r['dense_bytes']/1e6:.2f}/{r['csr_bytes']/1e6:.2f} MB", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.warmup, args.iters = 2, 5
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(1)  # edge-like single core, also removes thread-scheduling noise
    rows = probe(torch.device("cpu"), args.warmup, args.iters)
    gpu = get_device()
    if gpu.type == "cuda":
        rows += probe(gpu, args.warmup, args.iters)
    with open(os.path.join(args.out, "sparse_probe.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    save_json(collect_env(gpu, {"torch_num_threads_cpu_probe": 1}), os.path.join(args.out, "env_probe.json"))


if __name__ == "__main__":
    main()
