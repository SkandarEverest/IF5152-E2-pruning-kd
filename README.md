# IF5152 Reproducibility Project — Track E2: Pruning & Distillation

**Target papers**
- H. Li, A. Kadav, I. Durdanovic, H. Samet, H. P. Graf. *Pruning Filters for Efficient ConvNets.* ICLR 2017. Table 1 (VGG-16 on CIFAR-10).
- G. Hinton, O. Vinyals, J. Dean. *Distilling the Knowledge in a Neural Network.* 2015 (KD for accuracy recovery).

**Question:** does pruning give the accuracy, size and speed the paper reports? Does *unstructured* sparsity produce any real
wall-clock speedup on dense hardware? Does KD recover the accuracy lost to pruning?

Report: [`report.md`](report.md) / [`report.pdf`](report.pdf) (5 pages; `python tools/render_report.py` rebuilds the PDF). Figures and tables: [`results/`](results/) (`summary.md` has every number).

**Headline results (Kaggle T4 + 4-vCPU Xeon, seed 42):**

| Model | Top-1 | Params | MACs | ONNX MB | ORT CPU 1-thread speedup |
|---|---|---|---|---|---|
| VGG-16-BN dense | 92.92 % | 15.0 M | 313 M | 57.2 | 1.00× |
| Li et al. pruned-A + fine-tune | 92.89 % | 5.4 M | 206 M | 20.6 | 2.11× |
| 90 % unstructured + KD | 92.90 % | 15.0 M (1.75 M non-zero) | 313 M | 57.2 | 1.04× |
| 75 % filters + KD | 83.92 % | 0.99 M | 20 M | 3.8 | 16.9× |

## Reproduce

### Kaggle (used for the reported numbers)
Executed runs: main pipeline <https://www.kaggle.com/code/skandareverest/notebook2e147745d5> · BN-recalibration diagnostic <https://www.kaggle.com/code/skandareverest/e2-bn-recalib>

1. Upload `notebooks/e2_pruning_kd.ipynb` to Kaggle. In Settings, choose *Accelerator: GPU T4* and *Internet: On*.
2. **Save Version → Save & Run All**, then download `results.zip` from the version's Output.

### Command line (any CUDA machine)
```bash
pip install -r requirements.txt
python -m src.train_baseline --epochs 50            # dense VGG-16-BN baseline / KD teacher  -> checkpoints/vgg16_baseline.pt
python -m src.sweep --ft-epochs 10                  # pruning x {CE, KD} sweep               -> results/sweep.csv
python -m src.sparse_probe                          # dense vs CSR sparse GEMM probe         -> results/sparse_probe.csv
python -m src.plots                                 # figures + results/summary.md
python -m src.bn_recalib                            # root-cause diagnostic: BN recalibration after pruning -> results/bn_recalib.csv
```
Smoke test without a GPU or download: `E2_SYNTHETIC=1 python -m src.train_baseline --quick --device cpu`, and likewise for `src.sweep --quick`.
`python tools/build_notebook.py` regenerates the notebook from `src/`.

`notebooks/e2_pruning_kd.ipynb` is the executed Kaggle run with saved outputs. `notebooks/e2_bn_recalib.ipynb` is the executed follow-up diagnostic (about 5 minutes). On Kaggle, attach the first notebook's output as an input (*Add Input → Your Work*) so it can load `checkpoints/vgg16_baseline.pt`. Afterwards, only label placement in `fig3` was changed (`src/plots.py`); the figures in `results/` were regenerated from the same CSVs.

Seed = 42 everywhere. `cudnn.benchmark=True` is used, so runs are seeded but not bitwise deterministic.

## Layout
```
src/common.py         data (GPU-resident CIFAR-10 + GPU augmentation), CIFAR VGG-16-BN, train/eval, MAC counter, ONNX + latency
src/prune.py          global-L1 unstructured pruning; Li et al. L1 filter pruning (+ BN-gamma / random criteria), pruned-A config
src/train_baseline.py src/sweep.py src/sparse_probe.py src/plots.py
notebooks/            self-contained Kaggle notebook (with saved outputs)
results/              csv, json env dumps, logs, figures, summary.md (sparse_probe_m1_local.csv = same probe on a local Apple M1)
docs/                 AI-tool audit notes
```
