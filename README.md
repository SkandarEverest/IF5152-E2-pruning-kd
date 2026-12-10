# IF5152 Reproducibility Project — Track E2: Pruning & Distillation

**Target papers**
- H. Li, A. Kadav, I. Durdanovic, H. Samet, H. P. Graf. *Pruning Filters for Efficient ConvNets.* ICLR 2017. Table 1 (VGG-16 on CIFAR-10).
- G. Hinton, O. Vinyals, J. Dean. *Distilling the Knowledge in a Neural Network.* 2015 (KD for accuracy recovery).

**Question:** does pruning give the accuracy, size and speed the paper reports? Does *unstructured* sparsity produce any real
wall-clock speedup on dense hardware? Does KD recover the accuracy lost to pruning?

Report: [`report.md`](report.md). Figures and tables: [`results/`](results/).

## Reproduce

### Kaggle (used for the reported numbers)
1. Upload `notebooks/e2_pruning_kd.ipynb` to Kaggle. In Settings, choose *Accelerator: GPU T4* and *Internet: On*.
2. **Save Version → Save & Run All**, then download `results.zip` from the version's Output.

### Command line (any CUDA machine)
```bash
pip install -r requirements.txt
python -m src.train_baseline --epochs 50            # dense VGG-16-BN baseline / KD teacher  -> checkpoints/vgg16_baseline.pt
python -m src.sweep --ft-epochs 10                  # pruning x {CE, KD} sweep               -> results/sweep.csv
python -m src.sparse_probe                          # dense vs CSR sparse GEMM probe         -> results/sparse_probe.csv
python -m src.plots                                 # figures + results/summary.md
```
Smoke test without a GPU or download: `E2_SYNTHETIC=1 python -m src.train_baseline --quick --device cpu`, and likewise for `src.sweep --quick`.
`python tools/build_notebook.py` regenerates the notebook from `src/`.

Seed = 42 everywhere. `cudnn.benchmark=True` is used, so runs are seeded but not bitwise deterministic.

## Layout
```
src/common.py         data (GPU-resident CIFAR-10 + GPU augmentation), CIFAR VGG-16-BN, train/eval, MAC counter, ONNX + latency
src/prune.py          global-L1 unstructured pruning; Li et al. L1 filter pruning (+ BN-gamma / random criteria), pruned-A config
src/train_baseline.py src/sweep.py src/sparse_probe.py src/plots.py
notebooks/            self-contained Kaggle notebook (with saved outputs)
results/              csv, json env dumps, logs, figures, summary.md
docs/                 AI-tool audit notes
```
