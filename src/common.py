"""
Shared utilities for the E2 reproducibility project (Li et al. ICLR'17 filter pruning + Hinton'15 KD).

Design notes
------------
* CIFAR-10 is kept entirely on the accelerator as a normalized float tensor; random-crop (pad 4) and
  horizontal-flip augmentation run on the GPU. This removes the CPU DataLoader bottleneck of free-tier
  Kaggle/Colab (2–4 vCPUs) and makes every epoch cost a few seconds.
* The model is the CIFAR VGG-16-BN used by Li et al. (13 conv layers + a 512-d FC head, ~15.0M params,
  ~313M MACs), NOT torchvision's ImageNet VGG resized to 224 px as in the course lab.
* FLOPs are reported as multiply-accumulates (MACs), which is how Li et al. count them (3.13e8 for VGG-16).
"""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

# 'M' = 2x2 max-pool; integers are the default (unpruned) conv widths.
VGG16_LAYOUT = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]
VGG16_WIDTHS = [v for v in VGG16_LAYOUT if v != "M"]


# --------------------------------------------------------------------------------------------------
# Reproducibility / device
# --------------------------------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cudnn.benchmark trades bit-exactness for speed; runs are seeded but not bitwise deterministic.
    torch.backends.cudnn.benchmark = True


def get_device(preferred: Optional[str] = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def collect_env(device: torch.device, extra: Optional[dict] = None) -> dict:
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "device": str(device),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torchvision

        env["torchvision"] = torchvision.__version__
    except Exception:
        pass
    for mod in ("onnx", "onnxruntime", "numpy", "matplotlib"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env["gpu_name"] = p.name
        env["gpu_vram_gb"] = round(p.total_memory / 1024**3, 2)
        env["gpu_count"] = torch.cuda.device_count()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    env["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        env["cpu_model"] = platform.processor()
    try:
        out = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=10).stdout
        env["nvcc"] = out.strip().splitlines()[-1] if out else None
    except Exception:
        env["nvcc"] = None
    if extra:
        env.update(extra)
    return env


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


# --------------------------------------------------------------------------------------------------
# Data: CIFAR-10 resident on the device, GPU-side augmentation
# --------------------------------------------------------------------------------------------------
class DeviceCIFAR10:
    def __init__(
        self,
        root: str,
        device: torch.device,
        train_subset: Optional[int] = None,
        test_subset: Optional[int] = None,
    ):
        self.device = device
        if os.environ.get("E2_SYNTHETIC") == "1":  # smoke-test only: random tensors, no download
            g = torch.Generator().manual_seed(0)
            ntr, nte = train_subset or 512, test_subset or 256
            self.x_train = torch.randn(ntr, 3, 32, 32, generator=g).to(device)
            self.y_train = torch.randint(0, 10, (ntr,), generator=g).to(device)
            self.x_test = torch.randn(nte, 3, 32, 32, generator=g).to(device)
            self.y_test = torch.randint(0, 10, (nte,), generator=g).to(device)
            return
        from torchvision import datasets

        tr = datasets.CIFAR10(root=root, train=True, download=True)
        te = datasets.CIFAR10(root=root, train=False, download=True)
        mean = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)

        def to_tensor(arr, targets, n):
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
            x = (x - mean) / std
            y = torch.tensor(targets, dtype=torch.long)
            if n is not None:
                x, y = x[:n], y[:n]
            return x.to(device), y.to(device)

        self.x_train, self.y_train = to_tensor(tr.data, tr.targets, train_subset)
        self.x_test, self.y_test = to_tensor(te.data, te.targets, test_subset)
        self.device = device

    @property
    def n_train(self) -> int:
        return self.x_train.size(0)

    def sample_test_batch(self, n: int = 8) -> torch.Tensor:
        return self.x_test[:n].detach().cpu()


def gpu_augment(x: torch.Tensor) -> torch.Tensor:
    """Random 32x32 crop from a 4-px zero-padded image + random horizontal flip, fully batched."""
    b, c, h, w = x.shape
    dev = x.device
    xp = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (b,), device=dev)
    j = torch.randint(0, 9, (b,), device=dev)
    rows = (i[:, None] + torch.arange(h, device=dev))[:, None, :, None]  # B,1,H,1
    cols = (j[:, None] + torch.arange(w, device=dev))[:, None, None, :]  # B,1,1,W
    bidx = torch.arange(b, device=dev)[:, None, None, None]
    cidx = torch.arange(c, device=dev)[None, :, None, None]
    out = xp[bidx, cidx, rows, cols]
    flip = torch.rand(b, device=dev) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


# --------------------------------------------------------------------------------------------------
# Model: CIFAR VGG-16-BN with configurable per-layer widths (so structured pruning = new widths)
# --------------------------------------------------------------------------------------------------
class VGG(nn.Module):
    def __init__(self, widths: Optional[list[int]] = None, num_classes: int = 10):
        super().__init__()
        widths = list(widths or VGG16_WIDTHS)
        assert len(widths) == 13, "VGG-16 has 13 conv layers"
        self.widths = widths
        layers: list[nn.Module] = []
        c, it = 3, iter(widths)
        for v in VGG16_LAYOUT:
            if v == "M":
                layers.append(nn.MaxPool2d(2))
            else:
                wdt = next(it)
                layers += [nn.Conv2d(c, wdt, 3, padding=1, bias=False), nn.BatchNorm2d(wdt), nn.ReLU(inplace=True)]
                c = wdt
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def conv_bn_pairs(model: VGG) -> list[tuple[nn.Conv2d, nn.BatchNorm2d]]:
    mods = list(model.features)
    return [(m, mods[k + 1]) for k, m in enumerate(mods) if isinstance(m, nn.Conv2d)]


# --------------------------------------------------------------------------------------------------
# Training (CE or CE+KD) and evaluation
# --------------------------------------------------------------------------------------------------
def kd_loss(student_logits, teacher_logits, labels, T: float, alpha: float):
    s, t = student_logits.float(), teacher_logits.float()
    hard = F.cross_entropy(s, labels)
    soft = F.kl_div(F.log_softmax(s / T, dim=1), F.softmax(t / T, dim=1), reduction="batchmean") * (T * T)
    return (1.0 - alpha) * hard + alpha * soft


def _make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def evaluate(model: nn.Module, data: DeviceCIFAR10, bs: int = 1000) -> float:
    model.eval()
    amp = data.device.type == "cuda"
    correct = 0
    for k in range(0, data.x_test.size(0), bs):
        x = data.x_test[k : k + bs]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            pred = model(x).argmax(1)
        correct += (pred == data.y_test[k : k + bs]).sum().item()
    return 100.0 * correct / data.x_test.size(0)


def train(
    model: nn.Module,
    data: DeviceCIFAR10,
    epochs: int,
    lr: float,
    tag: str,
    weight_decay: float = 5e-4,
    batch_size: int = 256,
    warmup_epochs: float = 0.0,
    teacher: Optional[nn.Module] = None,
    T: float = 4.0,
    alpha: float = 0.7,
    log_rows: Optional[list] = None,
) -> dict:
    """SGD+Nesterov, (optional linear warm-up) + cosine LR. Returns timing / memory stats."""
    dev = data.device
    amp = dev.type == "cuda"
    model.to(dev)
    if teacher is not None:
        teacher.to(dev).eval()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(data.n_train / batch_size)
    total = max(1, epochs * steps_per_epoch)
    warm = int(warmup_epochs * steps_per_epoch)

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total - warm)
        return 0.5 * (1.0 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = _make_scaler(amp)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        te = time.time()
        perm = torch.randperm(data.n_train, device=dev)
        loss_sum, n_seen = 0.0, 0
        for k in range(0, data.n_train, batch_size):
            idx = perm[k : k + batch_size]
            x, y = gpu_augment(data.x_train[idx]), data.y_train[idx]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                out = model(x)
                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(x)
            loss = kd_loss(out, t_out, y, T, alpha) if teacher is not None else F.cross_entropy(out.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * y.size(0)
            n_seen += y.size(0)
        acc = evaluate(model, data)
        ep_time = time.time() - te
        print(f"  [{tag}] epoch {ep}/{epochs}  loss {loss_sum / n_seen:.4f}  test_acc {acc:.2f}%  ({ep_time:.1f}s)", flush=True)
        if log_rows is not None:
            log_rows.append({"run": tag, "epoch": ep, "loss": loss_sum / n_seen, "test_acc": acc, "epoch_s": ep_time})
    stats = {"train_s": time.time() - t0}
    if dev.type == "cuda":
        stats["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 1024**2
    return stats


# --------------------------------------------------------------------------------------------------
# Cost accounting: params, MACs (dense and non-zero), sizes
# --------------------------------------------------------------------------------------------------
def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    nnz = sum(int((p != 0).sum().item()) for p in model.parameters())
    return total, nnz


@torch.no_grad()
def count_macs(model: nn.Module, input_size=(1, 3, 32, 32)) -> tuple[int, int]:
    """Returns (dense MACs, MACs that touch a non-zero weight) for one image. Conv + Linear only."""
    dense, nonzero = [0], [0]
    hooks = []

    def conv_hook(m: nn.Conv2d, inp, out):
        hw = out.shape[2] * out.shape[3]
        dense[0] += m.weight.numel() * hw
        nonzero[0] += int((m.weight != 0).sum().item()) * hw

    def lin_hook(m: nn.Linear, inp, out):
        dense[0] += m.weight.numel()
        nonzero[0] += int((m.weight != 0).sum().item())

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    model(torch.zeros(input_size, device=dev))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return dense[0], nonzero[0]


def conv_weight_sparsity(model: nn.Module) -> float:
    z = t = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            z += int((m.weight == 0).sum().item())
            t += m.weight.numel()
    return 100.0 * z / max(t, 1)


def state_dict_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1024**2


def gzip_mb(path: str) -> float:
    with open(path, "rb") as f:
        return len(gzip.compress(f.read(), compresslevel=6)) / 1024**2


# --------------------------------------------------------------------------------------------------
# ONNX export + ONNX Runtime CPU benchmarking
# --------------------------------------------------------------------------------------------------
def export_onnx(model: nn.Module, path: str, opset: int = 17) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    m = model.to("cpu").eval()
    dummy = torch.zeros(1, 3, 32, 32)
    kwargs = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
    )
    try:
        torch.onnx.export(m, dummy, path, dynamo=False, **kwargs)
    except TypeError:  # torch < 2.5 has no `dynamo` kwarg
        torch.onnx.export(m, dummy, path, **kwargs)


def onnx_initializer_zero_frac(path: str) -> float:
    import onnx
    from onnx import numpy_helper

    mdl = onnx.load(path)
    z = t = 0
    for init in mdl.graph.initializer:
        a = numpy_helper.to_array(init)
        if a.ndim >= 2:  # weight tensors only
            z += int((a == 0).sum())
            t += a.size
    return 100.0 * z / max(t, 1)


def benchmark(fn: Callable[[], object], warmup: int, iters: int, sync_fn: Optional[Callable[[], None]] = None) -> dict:
    for _ in range(warmup):
        fn()
    if sync_fn:
        sync_fn()
    lat = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync_fn:
            sync_fn()
        lat.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(lat)
    return {"mean_ms": float(a.mean()), "p50_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95))}


def ort_session(path: str, threads: int):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


def ort_latency(path: str, threads: int, warmup: int, iters: int, batch: int = 1) -> dict:
    sess = ort_session(path, threads)
    x = np.random.RandomState(0).randn(batch, 3, 32, 32).astype(np.float32)
    return benchmark(lambda: sess.run(None, {"images": x}), warmup, iters)


def onnx_max_abs_diff(model: nn.Module, path: str, x: torch.Tensor) -> float:
    sess = ort_session(path, 1)
    with torch.no_grad():
        ref = model.to("cpu").eval()(x).numpy()
    got = sess.run(None, {"images": x.numpy().astype(np.float32)})[0]
    return float(np.abs(ref - got).max())


def torch_gpu_latency(model: nn.Module, device: torch.device, batch: int, warmup: int, iters: int) -> Optional[dict]:
    if device.type != "cuda":
        return None
    m = model.to(device).eval()
    x = torch.randn(batch, 3, 32, 32, device=device)

    def run():
        with torch.no_grad():
            m(x)

    return benchmark(run, warmup, iters, sync_fn=lambda: torch.cuda.synchronize())
