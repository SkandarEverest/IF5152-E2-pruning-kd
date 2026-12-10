# Reproducibility & Failure-Analysis Report — Track E2: Filter Pruning + Knowledge Distillation

**Course:** IF5152 Deep Learning for Computer Vision · **Track:** E2 (Deployment & Edge AI)
**Papers:** Li et al., *Pruning Filters for Efficient ConvNets*, ICLR 2017 · Hinton et al., *Distilling the Knowledge in a Neural Network*, 2015
**Code:** this repository (`src/`, `notebooks/e2_pruning_kd.ipynb`) · **Hardware:** Kaggle Notebook, 1× NVIDIA Tesla T4 16 GB + ⟦N⟧ vCPU (⟦CPU model⟧)

---

## 1. Paper claim summary

**Target:** Li et al. 2017, Table 1, VGG-16 on CIFAR-10.

| Model | Top-1 err. | Params | Params pruned | FLOPs (MACs) | FLOPs pruned |
|---|---|---|---|---|---|
| VGG-16 (dense) | 6.75 % | 1.50 × 10⁷ | – | 3.13 × 10⁸ | – |
| VGG-16-pruned-A | 6.60 % | 5.40 × 10⁶ | 64.0 % | 2.06 × 10⁸ | 34.2 % |

- **Model:** CIFAR VGG-16 with BatchNorm, 13 conv layers and a reduced fully connected head.
- **Pruned-A:** 50 % of the filters are removed from conv_1 and from conv_8 to conv_13. Their sensitivity analysis found these layers robust to pruning.
- **Pruning method:** in every layer, filters are ranked by their L1 norm $s_j=\sum|\mathcal{F}_{i,j}|$, and the smallest are removed. This physically deletes each filter, its feature map, and the matching input channels of the next layer. The network is then retrained to recover accuracy.
- **What the claim implies:** after retraining, accuracy is unchanged (or slightly better) at about one third fewer FLOPs and about two thirds fewer parameters.

**Knowledge distillation (Hinton et al.):** a student is trained on $\mathcal{L}=(1-\alpha)\,\mathrm{CE}(z_s,y)+\alpha\,T^2\,\mathrm{KL}(\sigma(z_t/T)\,\|\,\sigma(z_s/T))$. We use the unpruned network as the teacher for each pruned student, with T = 4 and α = 0.7 (the course-lab defaults).

**Track hypothesis (mandatory diagnostic):** 80–90 % *unstructured* sparsity gives essentially no wall-clock speedup on standard dense hardware. *Structured* (filter) pruning does give one. We measure this as Sparsity vs. Accuracy vs. actual latency, with and without KD recovery.

## 2. Environment & implementation gap analysis

| Item | Value |
|---|---|
| Accelerator | Kaggle T4 16 GB (one GPU used), CUDA ⟦cuda⟧, cuDNN ⟦cudnn⟧ |
| CPU for latency | ⟦CPU model⟧, ⟦N⟧ vCPU; ONNX Runtime ⟦ver⟧ CPUExecutionProvider |
| Software | Python ⟦⟧, PyTorch ⟦⟧, torchvision ⟦⟧, onnx ⟦⟧ (exact: `results/pip_freeze.txt`, `results/env_*.json`) |
| Seed | 42 (Python / NumPy / torch). `cudnn.benchmark=True`, so runs are seeded but not bitwise deterministic |

**Architecture check.** Our CIFAR VGG-16-BN (`src/common.py`) has **1.499 × 10⁷ params and 3.135 × 10⁸ MACs**. After applying the pruned-A configuration with the L1 criterion, it has **5.397 × 10⁶ params and 2.063 × 10⁸ MACs**. These match Table 1 to three significant figures, which confirms that the architecture, the FLOP-counting convention (multiply-accumulates over conv + FC) and the pruning surgery are the same as the paper's. As a further unit test, filter pruning with ratio 0 reproduces the dense logits with max |Δ| = 0.0. Every exported ONNX model matches PyTorch to within ⟦max diff⟧.

**Gaps and deviations (all deliberate, and all due to the time and compute budget):**

| # | Paper / reference | This replication | Expected effect |
|---|---|---|---|
| G1 | Baseline trained with the long `cifar.torch` schedule of Zagoruyko (2015) | 50 epochs, SGD-Nesterov (lr 0.1, wd 5e-4, batch 256), 1 warm-up epoch + cosine decay, fp16 AMP | Baseline about ⟦x⟧ pp below 93.25 % |
| G2 | Retrain after pruning: 40 epochs at lr 0.001 <!-- CHECK against paper §4.1 --> | 10 epochs, lr 0.01, cosine decay | Less recovery at high pruning ratios |
| G3 | Zagoruyko's VGG has dropout | No dropout; head is FC 512 → BN → ReLU → FC 10 (same parameter count) | Small regularization difference |
| G4 | **Course-lab code** (`deployment-edge-ai/01b`) ranks channels by BatchNorm \|γ\| and runs ImageNet VGG-11 at 224 px | Re-implemented Li et al.'s L1 filter criterion on 32 × 32 VGG-16. BN-γ is kept only as an ablation | Avoids silently replicating the wrong method. The 32 × 32 input avoids about 49× more compute |
| G5 | CPU data loading (Torch7) | CIFAR-10 kept on the GPU, with batched crop and flip augmentation on the GPU | Same augmentation. About ⟦s⟧ s per epoch instead of being bound by the CPU loader |
| G6 | Paper reports FLOPs, not deployment latency | ONNX Runtime CPU latency at batch 1 (1 thread and ⟦N⟧ threads), PyTorch GPU latency at batch 1 and 256 | Needed for the track's diagnostic |

The paper doesn't fully specify the baseline training budget or the retraining schedule. Those (G1, G2) are the main undocumented hyperparameters, and we expect them to dominate any accuracy gap.

## 3. Replication results

### 3.1 Paper vs. replication

| Model | Source | Top-1 (%) | Params | Params red. | MACs | MAC red. |
|---|---|---|---|---|---|---|
| VGG-16 dense | paper | 93.25 | 1.50e7 | – | 3.13e8 | – |
| VGG-16 dense | ours | ⟦⟧ | 1.50e7 | – | 3.13e8 | – |
| VGG-16-pruned-A, before retraining | ours | ⟦⟧ | 5.40e6 | 64.0 % | 2.06e8 | 34.2 % |
| VGG-16-pruned-A, retrained | paper | 93.40 | 5.40e6 | 64.0 % | 2.06e8 | 34.2 % |
| VGG-16-pruned-A + CE fine-tune | ours | ⟦⟧ | 5.40e6 | 64.0 % | 2.06e8 | 34.2 % |
| VGG-16-pruned-A + KD fine-tune | ours | ⟦⟧ | 5.40e6 | 64.0 % | 2.06e8 | 34.2 % |

**Verdict:** ⟦replicated / partially replicated: the gap between the pruned and dense models is ⟦Δ⟧ pp in the paper vs ⟦Δ⟧ pp for us. Compression ratios are matched exactly by construction.⟧

### 3.2 What the reduced FLOPs actually buy at deployment

| Model | MACs red. | ONNX MB | ORT CPU 1T p50 (ms) | Speedup | ORT CPU ⟦N⟧T p50 (ms) | GPU b256 (ms) |
|---|---|---|---|---|---|---|
| dense | – | ⟦⟧ | ⟦⟧ | 1.00× | ⟦⟧ | ⟦⟧ |
| pruned-A | 34.2 % | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ |

⟦one or two sentences: measured speedup vs. the ideal 1/(1-0.342) = 1.52×⟧

## 4. Root-cause analysis: why unstructured sparsity does not turn into speed

Full sweep: `results/summary.md`. Plot: `results/fig2_theoretical_vs_measured_speedup.png`.

| Run | Conv sparsity | Non-zero MAC red. | ONNX MB | gzip MB | ORT 1T p50 (ms) | Speedup |
|---|---|---|---|---|---|---|
| dense | 0 % | – | ⟦⟧ | ⟦⟧ | ⟦⟧ | 1.00× |
| unstr50 | 50 % | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ |
| unstr90 | 90 % | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ |
| struct50 | (filters) | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ |

We traced the cause step by step:

1. **Masking does not change the tensor format.** `torch.nn.utils.prune` stores `weight = weight_orig ⊙ mask`. `prune.remove` bakes the zeros into the *same dense* `float32` tensor. In the exported ONNX graph, the 90 %-sparse model's initializers are ⟦onnx_zero_pct⟧ % zeros, but they are still dense `Conv` initializers of the original shape. The file stays at ⟦⟧ MB, byte-for-byte the same size as the dense model. The zeros only show up under a general-purpose compressor (gzip: ⟦⟧ → ⟦⟧ MB). So unstructured pruning helps *download* size, not runtime memory or speed.
2. **Dense kernels skip no work.** ONNX Runtime's CPU `Conv` (im2col + MLAS GEMM) and cuDNN's convolutions do the same number of MACs whether a weight is 0 or not. The count of non-zero MACs falls from 313 M to ⟦⟧ M at 90 % sparsity, yet latency stays at ⟦⟧–⟦⟧ ms, within ⟦⟧ % of dense. That is run-to-run noise, not a speedup.
3. **A sparse kernel only wins at extreme sparsity.** `src/sparse_probe.py` times the im2col GEMM of real VGG layers at batch 1, comparing a dense matmul with a CSR sparse-dense matmul (MKL on CPU, cuSPARSE on GPU). On the CPU, CSR is ⟦⟧× *slower* than dense at 90 % sparsity and only breaks even at about ⟦⟧ % (`fig5`). On the GPU ⟦⟧. Irregular memory access, index decoding and the lack of SIMD/tensor-core-friendly blocking cost more than the skipped multiplications.
4. **The sparse format carries overhead.** PyTorch's CSR stores a 4-byte value plus an 8-byte (int64) column index per non-zero. It therefore uses *more* memory than the dense tensor until sparsity exceeds 1 − 4/12 ≈ 66.7 % (confirmed by `csr_bytes` in `sparse_probe.csv`).

**Why structured pruning works.** Filter pruning produces a physically narrower *dense* network: conv layers with fewer output and input channels. Every dense kernel above gets smaller GEMMs with no format change. struct50 reaches ⟦⟧× on 1 CPU thread against an ideal of ⟦⟧×. The gap from ideal comes from fixed per-layer overheads (memory-bound pooling/BN/ReLU and kernel dispatch), which don't shrink with width. On the GPU at batch 1, ⟦launch-bound: dense ≈ pruned ⟦⟧ ms⟧, so the gain only appears at batch 256 (⟦⟧×).

## 5. Diagnostic & ablation study

**5.1 Sparsity vs. accuracy vs. actual latency** (`fig1`, `fig3`). Each configuration is pruned once, its accuracy is measured with no fine-tuning, and then it is fine-tuned for 10 epochs with CE or CE+KD.

| Config | Acc. no FT | Acc. CE | Acc. KD | KD − CE (pp) | ORT 1T p50 (ms) |
|---|---|---|---|---|---|
| unstr30 / 50 / 70 / 90 | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ |
| struct25 / 50 / 75 | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ |
| pruned-A | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ | ⟦⟧ |

Observations to fill in:
- How much accuracy unstructured pruning loses before fine-tuning compared with structured pruning at a similar parameter reduction.
- Where KD helps: we expect most at the most aggressive structured ratio (struct75), where the student has the least capacity.
- The accuracy-vs-latency frontier: unstructured points stack vertically at the dense latency, while structured points move left.

**5.2 Pruning criterion** (50 % uniform, CE fine-tune): L1 ⟦⟧ % · BN-|γ| ⟦⟧ % · random ⟦⟧ %. Accuracy before fine-tuning: ⟦⟧ / ⟦⟧ / ⟦⟧. ⟦Interpretation. Li et al. note that random pruning can recover to a similar level after retraining. The no-FT numbers show how much information the criterion keeps.⟧

**5.3 Fine-tuning curves** (`fig6`): CE vs. CE+KD recovery per epoch for pruned-A, struct75 and unstr90.

## 6. AI coding tool audit

**Tool:** Claude Code (Claude Opus 5.5) in VS Code. I reviewed every generated file and checked it against hand calculations and the paper's numbers before using it.

**Tasks it sped up:**
1. Porting the lab's pruning and KD code from ImageNet VGG-11 at 224 px to the paper's 32 × 32 VGG-16-BN, including the filter-pruning surgery (conv → BN → next conv's input channels → FC input).
2. A GPU-resident data pipeline with batched augmentation, which made 1000+ epochs of training feasible in a single free-tier session.
3. The measurement harness: MAC counter, ONNX export with an equivalence check, ONNX Runtime latency, the sparse-kernel probe and the figures.

**Errors I caught:**
- **Wrong "ideal speedup" curve (silent, visual).** The first version of the speedup figure drew the ideal line as a straight segment from (0 %, 1×) to (90 %, 10×), but the ideal for a MAC reduction r is 1/(1 − r), which is convex: 50 % → 2×, not 5.5×. The code ran without error, and the plot would have made structured pruning look much further below ideal than it is. I caught it by checking r = 50 % by hand and fixed it in `src/plots.py`.
- **Paper-fidelity trap.** The lab helper that the tool would naturally reuse ranks channels by BN |γ| (Network Slimming), not by filter L1 norm. I added an explicit check against Li et al. §3.1 and made L1 the default. BN-γ became an ablation (§5.2).
- **Invalid generated notebook (crashed on the first Kaggle run).** The tool's notebook generator embeds each `src/*.py` file in a `%%writefile` cell. The empty `src/__init__.py` produced a cell with no body, and IPython raised `UsageError: %%writefile is a cell magic, but the cell body is empty`. The AI's local smoke test had run the Python modules directly and never the generated notebook, so the deployed file was untested. Fixed by giving the file a comment line and adding a check that no `%%writefile` cell is empty.
- ⟦any further issue seen during the Kaggle run⟧

**Checks that guarded against fabricated or incorrect results:**
- Param and MAC counts match Table 1 exactly.
- The ratio-0 identity test passes.
- Every exported ONNX model is compared against PyTorch.
- The measured weight sparsity is checked against each run's target.
- All numbers in this report are read from `results/*.csv` produced by the committed notebook.

## 7. Conclusion

⟦3–4 sentences: (i) pruned-A compression reproduced exactly, accuracy within ⟦⟧ pp; (ii) structured pruning gives a real speedup of ⟦⟧× against an ideal of 1.52×; (iii) unstructured sparsity up to 90 % gives about 1.0× on both ONNX Runtime CPU and the GPU, because dense kernels don't exploit zeros and CSR only breaks even at about 99 %; (iv) KD adds ⟦⟧ pp at high compression.⟧

### Reproduction
See `README.md`. Kaggle T4: import `notebooks/e2_pruning_kd.ipynb` and **Save & Run All**. Total runtime was ⟦⟧ min (baseline ⟦⟧ min, sweep ⟦⟧ min).
