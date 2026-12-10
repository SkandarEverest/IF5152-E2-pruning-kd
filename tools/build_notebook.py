"""Builds notebooks/e2_pruning_kd.ipynb, embedding src/*.py via %%writefile so the notebook is self-contained.

    python tools/build_notebook.py
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = ["__init__.py", "common.py", "prune.py", "train_baseline.py", "sweep.py", "sparse_probe.py", "plots.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# IF5152 Reproducibility Project — Track E2: Structured Filter Pruning (Li et al., ICLR'17) + Knowledge Distillation (Hinton et al., 2015)

**How to run on Kaggle:** Settings → *Accelerator: GPU T4* (x1 or x2, only one GPU is used) and *Internet: On*.
Then **Save Version → Save & Run All (Commit)**, which runs in the background, so you can close the tab.
When it finishes, open the version → *Output* → download `results.zip`.

Pipeline: (1) train the dense CIFAR VGG-16-BN baseline/teacher → (2) pruning sweep (unstructured vs. Li et al. L1 filter pruning,
fine-tuned with CE or CE+KD), measuring accuracy, params, MACs, ONNX size and ONNX Runtime CPU / PyTorch GPU latency → (3) sparse-kernel
probe → (4) figures + summary tables. The source of every step is in the `%%writefile` cells below (identical to `src/` in the repo).
"""),
    code("""
import os, subprocess
os.chdir("/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
!nvidia-smi
!nvcc --version | tail -2
!pip install -q onnx onnxruntime 2>&1 | tail -2
!python -c "import torch, torchvision, onnx, onnxruntime; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| tv', torchvision.__version__, '| onnx', onnx.__version__, '| ort', onnxruntime.__version__)"
!mkdir -p src results/logs checkpoints
"""),
]
for fn in SRC:
    with open(os.path.join(ROOT, "src", fn)) as f:
        body = f.read()
    cells.append(code(f"%%writefile src/{fn}\n{body}"))

cells += [
    md("## Step 1: Dense baseline / KD teacher (CIFAR VGG-16-BN, 50 epochs)"),
    code("!python -u -m src.train_baseline --epochs 50 --data /tmp/data 2>&1 | tee results/logs/train_baseline.log"),
    md("## Step 2: Pruning sweep (resumable: re-running skips finished runs)"),
    code("!python -u -m src.sweep --ft-epochs 10 --data /tmp/data 2>&1 | tee -a results/logs/sweep.log"),
    md("## Step 3: Sparse-kernel probe (dense GEMM vs CSR sparse GEMM)"),
    code("!python -u -m src.sparse_probe 2>&1 | tee results/logs/sparse_probe.log"),
    md("## Step 4: Figures and summary tables"),
    code("""
!python -m src.plots 2>&1 | tee results/logs/plots.log
!pip freeze | grep -iE "^(torch|torchvision|onnx|onnxruntime|numpy|matplotlib)==" > results/pip_freeze.txt; cat results/pip_freeze.txt
from IPython.display import Image, display
import glob
for p in sorted(glob.glob("results/fig*.png")):
    print(p); display(Image(p))
"""),
    code("!rm -f results.zip && zip -qr results.zip results && ls -la results results.zip"),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
out = os.path.join(ROOT, "notebooks", "e2_pruning_kd.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out)
