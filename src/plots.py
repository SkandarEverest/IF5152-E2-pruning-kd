"""
Step 4 — Figures + markdown summary tables from results/*.csv.

    python -m src.plots
"""

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C_UN, C_ST, C_DN = "#d1495b", "#00798c", "#444444"

# Li et al. ICLR'17, Table 1 (VGG-16 on CIFAR-10)
PAPER = {
    "dense": {"acc": 93.25, "params": 1.5e7, "flops": 3.13e8},
    "pruneA": {"acc": 93.40, "params": 5.4e6, "flops": 2.06e8, "flops_red": 34.2, "params_red": 64.0},
}


def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def by(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def fig_acc(rows, dense, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, kind, col, xkey, xlabel in (
        (axes[0], "unstructured", C_UN, "conv_sparsity_pct", "Conv weight sparsity (%)"),
        (axes[1], "structured", C_ST, "macs_red", "Real MAC reduction (%) (uniform L1 filter pruning)"),
    ):
        sub = [r for r in rows if r["kind"] == kind and r["criterion"] == "l1" and str(r["config"]).startswith(("unstr", "struct"))]
        for ft, ls, mk, lab in (("ce", "-", "o", "fine-tune CE"), ("kd", "-", "s", "fine-tune CE+KD"), ("noft", ":", "x", "no fine-tune")):
            pts = []
            for r in sub:
                if ft == "noft":
                    if r["ft"] == "ce":
                        pts.append((r[xkey], r["acc_noft"]))
                elif r["ft"] == ft:
                    pts.append((r[xkey], r["acc"]))
            pts.sort()
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker=mk, color=col,
                        alpha=1.0 if ft != "noft" else 0.6, mfc="white" if ft == "kd" else col, label=lab)
        ax.axhline(dense["acc"], color=C_DN, lw=1, ls="--", label=f"dense {dense['acc']:.2f}%")
        ax.set_xlabel(xlabel)
        ax.set_title(kind.capitalize())
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("CIFAR-10 test top-1 (%)")
    fig.suptitle("Accuracy vs. pruning level (VGG-16-BN, CIFAR-10)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_accuracy_vs_sparsity.png"), dpi=160)
    plt.close(fig)


def fig_latency(rows, dense, out):
    """Sparsity vs Accuracy vs Actual Latency: x = theoretical (non-zero) MAC reduction, y = measured speedup."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, key, title in (
        (axes[0], "ort1_p50_ms", "ONNX Runtime CPU, 1 thread, batch 1"),
        (axes[1], "ortN_p50_ms", f"ONNX Runtime CPU, {int(dense.get('ortN_threads', 0))} threads, batch 1"),
        (axes[2], "gpu_b256_mean_ms", "PyTorch GPU, batch 256"),
    ):
        if not dense.get(key):
            ax.set_visible(False)
            continue
        xi = [i for i in range(0, 91, 2)]
        ax.plot(xi, [1.0 / (1.0 - i / 100.0) for i in xi], color="#999999", ls="--", lw=1,
                label="ideal: 1/(1 - MAC reduction)")
        for kind, col in (("unstructured", C_UN), ("structured", C_ST)):
            sub = [r for r in rows if r["kind"] == kind and r["ft"] in ("ce", "none") and r["criterion"] == "l1"]
            xs = [r["macs_nnz_red"] for r in sub]
            ys = [dense[key] / r[key] for r in sub]
            ax.scatter(xs, ys, color=col, s=45, label=kind, zorder=3)
            for r, x, y in zip(sub, xs, ys):
                ax.annotate(r["config"], (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.axhline(1.0, color=C_DN, lw=1)
        ax.set_xlabel("Theoretical MAC reduction, counting only non-zero weights (%)")
        ax.set_ylabel("Measured speedup vs dense (x)")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(4.5, ax.get_ylim()[1]))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("FLOP reduction is not wall-clock speedup: unstructured sparsity runs on dense kernels")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_theoretical_vs_measured_speedup.png"), dpi=160)
    plt.close(fig)


def fig_tradeoff(rows, dense, out):
    """The track's mandatory plot: Accuracy vs Actual Latency, sized by sparsity, for both prune types +/- KD."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for kind, col in (("unstructured", C_UN), ("structured", C_ST)):
        for ft, mk in (("ce", "o"), ("kd", "s")):
            sub = [r for r in rows if r["kind"] == kind and r["ft"] == ft and r["criterion"] == "l1"]
            ax.scatter([r["ort1_p50_ms"] for r in sub], [r["acc"] for r in sub], marker=mk, s=60,
                       color=col, facecolors=col if ft == "ce" else "white", edgecolors=col, linewidths=1.5,
                       label=f"{kind} + {ft.upper()}")
            if kind == "structured" and ft == "kd":  # one label per config
                for r in sub:
                    off = (-30, -16) if r["config"] == "pruneA" else (6, 4)
                    ax.annotate(r["config"], (r["ort1_p50_ms"], r["acc"]), fontsize=8, xytext=off, textcoords="offset points")
    un = [r for r in rows if r["kind"] == "unstructured"]
    if un:
        lo, hi = min(r["ort1_p50_ms"] for r in un), max(r["ort1_p50_ms"] for r in un)
        ax.annotate(f"unstr30–90 (CE & KD):\nall {lo:.1f}–{hi:.1f} ms", (lo, min(r["acc"] for r in un)), fontsize=8,
                    xytext=(-95, -40), textcoords="offset points", arrowprops=dict(arrowstyle="->", color=C_UN), color=C_UN)
    ax.scatter([dense["ort1_p50_ms"]], [dense["acc"]], marker="*", s=200, color=C_DN, label="dense", zorder=4)
    ax.set_xscale("log")
    ax.set_xlabel("Measured latency, ONNX Runtime CPU 1 thread, batch 1 (ms, p50, log scale)")
    ax.set_ylabel("CIFAR-10 test top-1 (%)")
    ax.set_title("Accuracy vs. actual latency")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_accuracy_vs_latency.png"), dpi=160)
    plt.close(fig)


def fig_size(rows, out):
    sub = [r for r in rows if r["ft"] in ("none", "ce") and r["criterion"] in ("l1", "-")]
    sub.sort(key=lambda r: (r["kind"] != "dense", r["kind"], r["target"] if isinstance(r["target"], float) else 0))
    names = [r["config"] for r in sub]
    x = range(len(sub))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar([i - 0.2 for i in x], [r["onnx_mb"] for r in sub], 0.4, label="ONNX file (MB)", color="#7a7a7a")
    ax.bar([i + 0.2 for i in x], [r["onnx_gzip_mb"] for r in sub], 0.4, label="gzip(ONNX) (MB)", color="#e0a458")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("MB")
    ax.set_title("Deployed size: unstructured zeros are still stored densely (only a compressor sees them)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_model_size.png"), dpi=160)
    plt.close(fig)


def fig_probe(probe, out):
    if not probe:
        return
    devices = sorted({r["device"] for r in probe})
    fig, axes = plt.subplots(1, len(devices), figsize=(6.5 * len(devices), 4.2), squeeze=False)
    for ax, d in zip(axes[0], devices):
        for layer in sorted({r["layer"] for r in probe if r["device"] == d}):
            sub = sorted([r for r in probe if r["device"] == d and r["layer"] == layer], key=lambda r: r["sparsity"])
            ax.plot([100 * r["sparsity"] for r in sub], [r["speedup_sparse_over_dense"] for r in sub], marker="o", label=layer)
        ax.axhline(1.0, color=C_DN, lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_xlabel("Weight sparsity (%)")
        ax.set_ylabel("CSR sparse GEMM speedup over dense (x, log)")
        ax.set_title(f"Sparse vs dense GEMM, batch-1 VGG layer shapes ({d.upper()})")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig5_sparse_kernel_probe.png"), dpi=160)
    plt.close(fig)


def fig_curves(log, out):
    if not log:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for run in sorted({r["run"] for r in log}):
        if not run.startswith(("pruneA", "unstr90", "struct75")):
            continue
        sub = [r for r in log if r["run"] == run]
        ax.plot([r["epoch"] for r in sub], [r["test_acc"] for r in sub], marker=".", label=run,
                ls="-" if run.endswith("_kd") else "--")
    ax.set_xlabel("Fine-tune epoch")
    ax.set_ylabel("Test top-1 (%)")
    ax.set_title("Fine-tuning recovery: CE (dashed) vs CE+KD (solid)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig6_finetune_curves.png"), dpi=160)
    plt.close(fig)


def fmt(v, nd=2):
    return "–" if v in (None, "") else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def write_summary(rows, dense, probe, out):
    L = []
    L.append("## Paper vs. replication (Li et al. ICLR'17, Table 1, VGG-16 / CIFAR-10)\n")
    L.append("| Model | Source | Top-1 (%) | Params | Params red. | MACs | MAC red. |")
    L.append("|---|---|---|---|---|---|---|")
    L.append(f"| VGG-16 dense | paper | {PAPER['dense']['acc']} | 1.50e7 | – | 3.13e8 | – |")
    L.append(f"| VGG-16 dense | ours | {fmt(dense['acc'])} | {dense['params']:.2e} | – | {dense['macs']:.2e} | – |")
    L.append(f"| VGG-16-pruned-A | paper | {PAPER['pruneA']['acc']} | 5.40e6 | 64.0% | 2.06e8 | 34.2% |")
    for r in by(rows, config="pruneA"):
        L.append(f"| VGG-16-pruned-A + {r['ft'].upper()} | ours | {fmt(r['acc'])} (no FT: {fmt(r['acc_noft'])}) | "
                 f"{r['params']:.2e} | {fmt(r['params_red'],1)}% | {r['macs']:.2e} | {fmt(r['macs_red'],1)}% |")
    L.append("")
    L.append("## Full sweep\n")
    L.append("| Run | Acc no-FT | Acc | Conv sparsity % | Params (nnz) | MACs dense / nnz (M) | ONNX MB | gzip MB | "
             "ORT 1T p50 ms | ORT NT p50 ms | GPU b256 ms | Speedup ORT-1T |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        L.append(
            f"| {r['run']} | {fmt(r['acc_noft'])} | {fmt(r['acc'])} | {fmt(r['conv_sparsity_pct'],1)} | "
            f"{r['params']/1e6:.2f}M ({r['params_nnz']/1e6:.2f}M) | {r['macs']/1e6:.0f} / {r['macs_nnz']/1e6:.0f} | "
            f"{fmt(r['onnx_mb'],1)} | {fmt(r['onnx_gzip_mb'],1)} | {fmt(r['ort1_p50_ms'],3)} | {fmt(r['ortN_p50_ms'],3)} | "
            f"{fmt(r['gpu_b256_mean_ms'],2)} | x{dense['ort1_p50_ms']/r['ort1_p50_ms']:.2f} |")
    if probe:
        L.append("\n## Sparse-kernel probe (p50 ms, batch 1)\n")
        L.append("| Device | Layer | Sparsity | Dense ms | CSR ms | CSR speedup |")
        L.append("|---|---|---|---|---|---|")
        for p in probe:
            L.append(f"| {p['device']} | {p['layer']} | {p['sparsity']:.2f} | {p['dense_ms']:.4f} | {p['sparse_csr_ms']:.4f} | x{p['speedup_sparse_over_dense']:.2f} |")
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    rows = load_csv(os.path.join(args.results, "sweep.csv"))
    probe = load_csv(os.path.join(args.results, "sparse_probe.csv"))
    log = load_csv(os.path.join(args.results, "train_log_sweep.csv"))
    assert rows, "results/sweep.csv is empty — run src.sweep first"
    dense = by(rows, config="dense")[0]
    for r in rows:
        r["params_red"] = 100 * (1 - r["params"] / dense["params"])
        r["macs_red"] = 100 * (1 - r["macs"] / dense["macs"])
        r["macs_nnz_red"] = 100 * (1 - r["macs_nnz"] / dense["macs"])
    fig_acc(rows, dense, args.results)
    fig_latency(rows, dense, args.results)
    fig_tradeoff(rows, dense, args.results)
    fig_size(rows, args.results)
    fig_probe(probe, args.results)
    fig_curves(log, args.results)
    write_summary(rows, dense, probe, args.results)
    with open(os.path.join(args.results, "summary.md")) as f:
        print(f.read())
    print("figures written to", args.results)


if __name__ == "__main__":
    main()
