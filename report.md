# Reproducibility & Failure-Analysis Report — Track E2: Filter Pruning + Knowledge Distillation

**Course:** IF5152 Deep Learning for Computer Vision · **Track:** E2 (Deployment & Edge AI)
**Papers:** Li et al., *Pruning Filters for Efficient ConvNets*, ICLR 2017 · Hinton et al., *Distilling the Knowledge in a Neural Network*, 2015
**Code:** this repository (`src/`, `notebooks/e2_pruning_kd.ipynb`) · **Hardware:** Kaggle Notebook, NVIDIA Tesla T4 (one of two assigned GPUs used) + 4 vCPU Intel Xeon @ 2.00 GHz

> **Summary.**
> - **Compression replicated exactly.** VGG-16-pruned-A has 5.40 × 10⁶ params (−64.0 %) and 2.06 × 10⁸ MACs (−34.2 %), the same as the paper.
> - **Accuracy reproduced relative to our own baseline.** After retraining, pruned-A reaches 92.89 % against our dense 92.92 % (−0.03 pp; the paper reports +0.15 pp). In absolute terms we are 0.51 pp below the paper's 93.40 %, because our baseline is 0.33 pp weaker and our retraining is shorter.
> - **Structured pruning gives real speed.** It runs 2.11× faster on ONNX Runtime CPU, even more than the 1.52× its FLOP reduction predicts.
> - **Unstructured pruning gives none.** At up to 90 % conv-weight sparsity we measured 0.97–1.04× on CPU and 0.95–1.03× on GPU, with an unchanged 57.2 MB ONNX file. We trace why in §4.

---

## 1. Paper claim summary

**Target:** Li et al. 2017, Table 1, VGG-16 on CIFAR-10.

| Model | Top-1 err. | Params | Params pruned | FLOPs (MACs) | FLOPs pruned |
|---|---|---|---|---|---|
| VGG-16 (dense) | 6.75 % | 1.50 × 10⁷ | – | 3.13 × 10⁸ | – |
| VGG-16-pruned-A | 6.60 % | 5.40 × 10⁶ | 64.0 % | 2.06 × 10⁸ | 34.2 % |

- **Model:** CIFAR VGG-16 with BatchNorm, 13 conv layers and a reduced fully connected head.
- **Pruned-A:** 50 % of the filters are removed from conv_1 and from conv_8 to conv_13. The paper's sensitivity analysis found these layers robust to pruning.
- **Pruning method:** in every layer, filters are ranked by their L1 norm $s_j=\sum|\mathcal{F}_{i,j}|$, and the smallest are removed. This physically deletes each filter, its feature map, and the matching input channels of the next layer. The network is then retrained.
- **What the claim implies:** no loss of accuracy at about one third fewer FLOPs and about two thirds fewer parameters.

**Knowledge distillation (Hinton et al.):** a student is trained on $\mathcal{L}=(1-\alpha)\,\mathrm{CE}(z_s,y)+\alpha\,T^2\,\mathrm{KL}(\sigma(z_t/T)\,\|\,\sigma(z_s/T))$. We use the unpruned network as the teacher for each pruned student, with T = 4 and α = 0.7 (the course-lab defaults).

**Track hypothesis (mandatory diagnostic):** 80–90 % *unstructured* sparsity gives no wall-clock speedup on standard dense hardware, while *structured* filter pruning does. We measure this as Sparsity vs. Accuracy vs. actual latency, with and without KD recovery.

## 2. Environment & implementation gap analysis

| Item | Value |
|---|---|
| Accelerator | Kaggle Tesla T4 (14.56 GiB usable), CUDA 13.0, cuDNN 9.27. Peak training memory ≤ 1.9 GB, so VRAM was never a constraint |
| CPU for latency | Intel Xeon @ 2.00 GHz, 4 vCPU. ONNX Runtime 1.32.0, CPUExecutionProvider, all graph optimizations on |
| Software | Python 3.13.16, PyTorch 2.11.0+cu130, torchvision 0.26.0, onnx 1.23.2, NumPy 2.1.3 (`results/pip_freeze.txt`, `results/env_*.json`) |
| Seed / determinism | 42 for Python / NumPy / torch. `cudnn.benchmark=True`, so runs are seeded but not bitwise deterministic. One seed per configuration |
| Runtime | 67 min for the whole notebook: baseline 8.6 min (10.3 s/epoch), sweep of 19 runs 29.4 min |

**Architecture check.** Our CIFAR VGG-16-BN (`src/common.py`) has **1.499 × 10⁷ params and 3.135 × 10⁸ MACs**. After the pruned-A surgery with the L1 criterion it has **5.397 × 10⁶ params and 2.063 × 10⁸ MACs**. Both match Table 1 to three significant figures, which confirms that the architecture, the FLOP convention (multiply-accumulates over conv + FC) and the pruning surgery are the same as the paper's. As unit tests:
- Filter pruning with ratio 0 reproduces the dense logits with max |Δ| = 0.0.
- All 19 exported ONNX models match PyTorch to within max |Δ| ≤ 3.8 × 10⁻⁶.
- Every unstructured model reaches exactly its target conv sparsity: 30.0 / 50.0 / 70.0 / 90.0 %.

**Gaps and deviations** (G1–G2 are hyperparameters the paper does not fully specify; G3–G6 are deliberate changes):

| # | Paper / reference | This replication | Observed effect |
|---|---|---|---|
| G1 | Baseline trained with Zagoruyko's (2015) `cifar.torch` schedule, much longer than 50 epochs | 50 epochs, SGD-Nesterov (lr 0.1, wd 5e-4, batch 256), 1 warm-up epoch + cosine decay, fp16 AMP | Baseline 92.92 % vs 93.25 % (−0.33 pp) |
| G2 | Retrain after pruning: 40 epochs at lr 0.001 <!-- CHECK against paper §4.1 --> | 10 epochs, lr 0.01, cosine decay | Fully recovers pruned-A. Probably limits struct75 |
| G3 | Zagoruyko's VGG has dropout | No dropout; head is FC 512 → BN → ReLU → FC 10 (same parameter count) | Small regularization difference |
| G4 | The **course-lab code** (`deployment-edge-ai/01b`) ranks channels by BatchNorm \|γ\| and runs ImageNet VGG-11 at 224 px | Re-implemented Li et al.'s L1 filter criterion on 32 × 32 VGG-16. BN-γ is kept as an ablation (§5.2) | Avoids silently replicating a different method. The 32 × 32 input avoids about 49× more compute |
| G5 | CPU data loading (Torch7) | CIFAR-10 kept on the GPU, with batched crop and flip augmentation on the GPU | Same augmentation at 10.3 s/epoch, not bound by the 4-vCPU loader |
| G6 | The paper reports FLOPs, not deployment latency | ONNX Runtime CPU at batch 1 (1 and 4 threads, p50 over 200 runs), PyTorch GPU at batch 1 and 256 | Needed for the track diagnostic |

## 3. Replication results

### 3.1 Paper vs. replication

| Model | Source | Top-1 (%) | Δ vs own dense | Params | MACs |
|---|---|---|---|---|---|
| VGG-16 dense | paper | 93.25 | – | 1.50e7 | 3.13e8 |
| VGG-16 dense | **ours** | **92.92** | – | 1.50e7 | 3.13e8 |
| VGG-16-pruned-A, retrained | paper | 93.40 | +0.15 | 5.40e6 (−64.0 %) | 2.06e8 (−34.2 %) |
| VGG-16-pruned-A, before fine-tuning | **ours** | 13.00 | −79.92 | 5.40e6 (−64.0 %) | 2.06e8 (−34.2 %) |
| VGG-16-pruned-A + CE fine-tune (10 ep) | **ours** | **92.89** | −0.03 | 5.40e6 (−64.0 %) | 2.06e8 (−34.2 %) |
| VGG-16-pruned-A + KD fine-tune (10 ep) | **ours** | 92.80 | −0.12 | 5.40e6 (−64.0 %) | 2.06e8 (−34.2 %) |

**Verdict: replicated, with an explained absolute gap.**
- **The central claim holds.** Removing 64 % of the parameters and 34 % of the FLOPs with L1 filter pruning costs essentially no accuracy after retraining: −0.03 pp for us, +0.15 pp in the paper.
- **The 0.51 pp absolute gap** (92.89 vs 93.40) comes mostly from the weaker baseline (G1, 0.33 pp). With a single seed, we cannot distinguish the remaining 0.18 pp from run-to-run noise.
- **We did not reproduce the paper's small *improvement* from pruning.**

**Not in the paper: pruned-A collapses to 13.00 % before retraining.** Li et al.'s sensitivity analysis (their Fig. 2b) prunes one layer at a time, which suggests that conv_8 to conv_13 are individually robust. Pruning seven layers *at once* is not. Our hypotheses (not yet tested):
- **(i) The filter-norm signal is weak.** Each conv is followed by BatchNorm, which divides its output by the running standard deviation, so a filter's weight scale, and with it its L1 norm, has little effect on its output.
- **(ii) Errors compound through stale BN statistics.** The deleted channels' post-ReLU activations have non-zero mean, so removing them shifts the next layer's pre-activations. The downstream BN running statistics don't reflect that shift, and the error compounds over the remaining layers.

Two observations support (i): before fine-tuning, the L1, BN-|γ| and *random* criteria all give chance accuracy (10.00 %) at 50 % uniform pruning (§5.2), and even 25 % uniform pruning drops to 24.83 %. A direct test would re-estimate the BN statistics on about 2 k training images, with no gradient steps, before evaluating.

### 3.2 What the reduced FLOPs buy at deployment

| Model | MACs red. | ONNX MB | ORT CPU 1T p50 ms (speedup) | ORT CPU 4T p50 ms (speedup) | GPU b1 ms | GPU b256 ms (speedup) |
|---|---|---|---|---|---|---|
| dense | – | 57.2 | 9.56 (1.00×) | 5.29 (1.00×) | 2.54 | 33.6 (1.00×) |
| pruned-A | 34.2 % (ideal 1.52×) | 20.6 | 4.54 (**2.11×**) | 2.64 (2.00×) | 1.78 | 20.4 (1.65×) |

On CPU at batch 1, **pruned-A beats the 1.52× its FLOP reduction predicts**. The layers that pruned-A thins (conv_8 to conv_13) hold **88.2 % of the conv weights but only 39.2 % of the MACs**, because they run at 4 × 4 and 2 × 2 spatial resolution, so each weight is used only 16 or 4 times per image. Those layers are therefore limited by memory bandwidth (loading weights), not by arithmetic. As a result, the CPU speedup (2.11×) falls between the MAC ratio (1.52×) and the parameter ratio (2.78×).

On the GPU at batch 256 each weight is reused 256× more often, so the layers become limited by arithmetic, and the speedup (1.65×) moves back towards the MAC ratio. At GPU batch 1 the gain is only 1.43×, because there the time is dominated by the fixed cost of launching each layer's kernel. FLOPs alone are therefore a poor predictor of latency in both directions.

## 4. Root-cause analysis: why unstructured sparsity does not become speed

![fig2](results/fig2_theoretical_vs_measured_speedup.png)

| Run | Conv sparsity | Non-zero MAC red. | ONNX MB | gzip MB | ORT 1T p50 (ms) | 1T speedup | GPU b256 speedup |
|---|---|---|---|---|---|---|---|
| dense | 0 % | – | 57.2 | 53.1 | 9.56 | 1.00× | 1.00× |
| unstr30 (CE) | 30 % | 12.0 % | 57.2 | 41.5 | 9.49 | 1.01× | 0.97× |
| unstr50 (CE) | 50 % | 21.0 % | 57.2 | 32.1 | 9.84 | 0.97× | 0.99× |
| unstr70 (CE) | 70 % | 34.1 % | 57.2 | 21.8 | 9.74 | 0.98× | 0.99× |
| unstr90 (CE) | 90 % | 57.7 % | 57.2 | 10.4 | 9.47 | 1.01× | 1.03× |
| struct50 (CE) | 50 % of filters | 74.8 % | 14.6 | 13.5 | 2.03 | **4.70×** | **2.69×** |

Across all 8 unstructured runs (CE and KD), the speedup is **0.97–1.04×** on 1 CPU thread, **1.02–1.08×** on 4 threads and **0.95–1.03×** on the GPU at batch 256. We traced the cause step by step:

1. **Masking does not change the tensor format.** `torch.nn.utils.prune` computes `weight_orig ⊙ mask`, and `prune.remove` bakes the zeros into the *same dense* `float32` tensor. In the exported ONNX graph of unstr90, 88.4 % of all weight-tensor entries are zeros. (It's 90 % of the conv weights; the unpruned FC weights make up the rest.) Yet the file is still **57.2 MB, the same as dense**, because the initializers are dense `Conv` weights of the original shape. The zeros only show up under a general-purpose compressor (gzip: 53.1 → 10.4 MB). So unstructured pruning reduces *download* size, but not runtime memory or compute.
2. **Dense kernels skip no work.** ONNX Runtime's CPU `Conv` (im2col + MLAS GEMM) and cuDNN multiply by zero exactly as fast as by any other value. The non-zero MAC count falls from 313 M to 133 M at 90 % sparsity, yet the 1-thread latency stays at 9.19–9.84 ms, the same range as dense (9.56 ms) and within run-to-run noise (p95 of about 10–12 ms).
3. **Global L1 pruning removes the "cheap" weights.** At 90 % conv sparsity the non-zero MAC count falls by only 57.7 %. The global magnitude threshold prunes mostly the weight-heavy, MAC-light late layers (conv_8 to conv_13). Even a perfect sparse kernel could therefore give at most 1/(1 − 0.577) = 2.36×, not 10×.
4. **Sparse kernels only win at high sparsity, and how high depends on the hardware** (`src/sparse_probe.py`, ![fig5](results/fig5_sparse_kernel_probe.png)). We timed the im2col GEMM of real VGG layers at batch 1, comparing a dense matmul with a CSR sparse-dense matmul:

   | Hardware (1 thread on CPU) | Break-even sparsity | CSR speedup at 70 % / 90 % / 99 % |
   |---|---|---|
   | Kaggle Xeon CPU (MKL) | about 80 % (conv3/4), about 90 % (conv2) | 0.41–0.73× / 1.16–1.82× / 7.9–15.6× |
   | Kaggle T4 GPU (cuSPARSE) | about 95 % | 0.33–0.61× / 0.84–0.90× / 1.14–2.11× |
   | Local Apple M1 CPU (`results/sparse_probe_m1_local.csv`) | about 99 % | 0.03–0.05× / 0.09–0.14× / 0.94–1.52× |

   At our realistic sparsities (≤ 90 %), a CSR kernel is *slower* than dense on the GPU and on the M1. On the M1 the dense GEMM is 7.5× faster than on the Xeon (0.084 vs 0.634 ms for conv3_x), so sparsity has far less time to save. Sparse kernels lose because of irregular memory access, index decoding and the lack of SIMD- and tensor-core-friendly blocking. None of this is used anyway: ONNX Runtime's and cuDNN's standard conv paths never dispatch a sparse kernel for a dense-format graph.
5. **The sparse format also costs memory.** CSR stores a 4-byte value plus an 8-byte (int64) column index per non-zero, so it only uses less memory than the dense tensor above 1 − 4/12 ≈ 66.7 % sparsity. Measured on conv3_x: 3.54 MB at 50 % vs 2.36 MB dense, 2.13 MB at 70 %.

**Why structured pruning works:** filter pruning produces a physically narrower *dense* network, so the same dense kernels simply run on smaller matrices. On 1 CPU thread the measured speedup tracks or exceeds the MAC ideal:

| Model | Measured | MAC ideal |
|---|---|---|
| struct25 | 1.85× | 1.77× |
| struct50 | 4.70× | 3.97× |
| struct75 | 15.8× | 15.7× |

Two places fall short of the ideal, both because of fixed per-layer costs that don't shrink with width:
- **4 threads:** struct75 reaches 11.5×, because multithreading tiny GEMMs adds overhead.
- **GPU:** 5.55× at batch 256 and only 1.43× at batch 1, where kernel launches dominate.

## 5. Diagnostic & ablation study

**5.1 Sparsity vs. accuracy vs. actual latency.** Each configuration is pruned once, measured with no fine-tuning, and then fine-tuned for 10 epochs with CE or CE+KD.

![fig3](results/fig3_accuracy_vs_latency.png)

| Config | Acc. no FT | Acc. CE | Acc. KD | KD − CE (pp) | ORT 1T p50 (ms) | Speedup |
|---|---|---|---|---|---|---|
| unstr30 | 92.91 | 92.91 | 92.93 | +0.02 | 9.49 | 1.01× |
| unstr50 | 92.94 | 92.92 | 92.94 | +0.02 | 9.84 | 0.97× |
| unstr70 | 84.52 | 92.79 | 92.92 | +0.13 | 9.74 | 0.98× |
| unstr90 | 10.00 | 92.79 | 92.90 | +0.11 | 9.47 | 1.01× |
| struct25 | 24.83 | 92.73 | 92.82 | +0.09 | 5.18 | 1.85× |
| pruned-A | 13.00 | 92.89 | 92.80 | −0.09 | 4.54 | 2.11× |
| struct50 | 10.00 | 91.50 | 91.51 | +0.01 | 2.03 | 4.70× |
| struct75 | 10.00 | 81.51 | **83.92** | **+2.41** | 0.60 | 15.8× |

(Speedup = ONNX Runtime, 1 CPU thread, CE models.)

- **Unstructured pruning is "free" in accuracy and in speed.** Even 90 % sparsity recovers to 92.79–92.90 %. The weights keep their original positions, and the sparse network recovers fast: unstr90 is back at 92.2 % after one epoch (`fig6`). But the latency doesn't move.
- **Structured pruning trades accuracy for real speed.** Its accuracy/latency frontier dominates: pruned-A and struct25 are about 2× faster at ≤ 0.2 pp accuracy cost, and struct50 is 4.7× faster at −1.4 pp. At 75 % (only 0.99 M params) the network runs short of capacity: −11.4 pp with CE.
- **KD helps only when the capacity gap is large.** It adds **+2.41 pp at struct75**, and the KD student is ahead from the first epoch (50.1 % vs 21.9 %, `fig6`). Elsewhere the difference is within ±0.13 pp, which a single seed cannot resolve. For pruned-A, KD is slightly behind (−0.09 pp) and converges more slowly: 88.4 % vs 90.9 % after epoch 1. The student already has enough capacity to match its teacher (92.92 %), so the α = 0.7 soft-target term mostly replaces useful hard-label signal.

![fig1](results/fig1_accuracy_vs_sparsity.png)

**5.2 Pruning criterion** (50 % uniform filter pruning, 10-epoch CE fine-tune):

| Criterion | Acc. no FT | Acc. after FT | ORT 1T p50 (ms) |
|---|---|---|---|
| L1 filter norm (Li et al.) | 10.00 | **91.50** | 2.03 |
| BN \|γ\| (course lab / Network Slimming) | 10.00 | 91.46 | 1.99 |
| Random | 10.00 | 90.80 | 2.01 |

L1 and BN-|γ| are equivalent (0.04 pp apart). Both beat random by about 0.7 pp, so the criterion matters, but much less than retraining does. Every criterion is at chance before fine-tuning, which supports hypothesis (i) in §3.1. All three networks have identical shapes, so their latencies are identical within noise.

**5.3 Fine-tuning curves** (`results/fig6_finetune_curves.png`) show per-epoch CE vs CE+KD recovery for pruned-A, struct75 and unstr90. Model sizes are in `results/fig4_model_size.png`.

## 6. AI coding tool audit

**Tool:** Claude Code (Claude Opus 5.5) in VS Code. I reviewed every generated file and checked it against hand calculations and the paper's numbers before using it.

**Tasks it sped up:**
1. Porting the lab's pruning and KD code from ImageNet VGG-11 at 224 px to the paper's 32 × 32 VGG-16-BN, including the filter-pruning surgery (conv → BN → next conv's input channels → FC input).
2. A GPU-resident data pipeline with batched augmentation: 10.3 s per epoch, so the baseline plus 19 fine-tuning runs fit in 67 minutes on a free T4.
3. The measurement harness: MAC counter, ONNX export with an equivalence check, ONNX Runtime latency, the sparse-kernel probe and the figures.

**Errors and issues found:**
- **Invalid generated notebook (crashed on the first Kaggle run).** The tool's notebook generator embeds each `src/*.py` file in a `%%writefile` cell. The empty `src/__init__.py` produced a cell with no body, and IPython raised `UsageError: %%writefile is a cell magic, but the cell body is empty`. The AI's local smoke test had run the Python modules directly but never the generated notebook, so the deployed file was untested. Fixed by giving the file a comment line, adding a check that no `%%writefile` cell is empty, and then running the generated notebook end to end locally (nbconvert, quick mode) before resubmitting.
- **Wrong "ideal speedup" curve (silent, visual).** The first version of the speedup figure drew the ideal line as a straight segment from (0 %, 1×) to (90 %, 10×), but the ideal for a MAC reduction r is 1/(1 − r), which is convex: 50 % → 2×, not 5.5×. The code ran without error, and the plot would have made structured pruning look far below ideal. Caught by checking r = 50 % by hand.
- **Paper-fidelity trap.** The lab helper that the tool would naturally reuse ranks channels by BN |γ| (Network Slimming), not by Li et al.'s filter L1 norm. Re-implemented with L1 as the default. BN-γ became an explicit ablation (§5.2), which turned out to give the same accuracy.
- **A warning I investigated: `lr_scheduler.step()` called before `optimizer.step()`.** This appeared on Kaggle only, because mixed precision runs only on CUDA. With fp16 AMP, `GradScaler` skips the first optimizer step(s) whenever its initial loss scale (2¹⁶) overflows to inf/NaN gradients. Our loop calls `sched.step()` every iteration regardless. I judged it benign: the cosine schedule just starts one step late, out of 9,800 baseline steps. It's documented here instead of being silenced.

**Checks against fabricated or incorrect results:**
- Param and MAC counts match the paper's Table 1 exactly.
- The ratio-0 identity test gives max |Δ| = 0.
- Every exported ONNX model is checked against PyTorch (max |Δ| ≤ 3.8e-6).
- The measured sparsity of each run equals its target.
- Every number in this report is read from `results/*.csv` and the logs produced by the notebook. None was typed in by hand from the AI's output.

## 7. Conclusion

- **The paper's claim holds.** L1 filter pruning of VGG-16 (pruned-A) reproduces exactly the paper's 64 % parameter and 34 % FLOP reduction, and retraining brings accuracy back to within 0.03 pp of our baseline. In absolute terms we are 0.51 pp below the paper, mainly because our baseline is shorter-trained.
- **Structured pruning turns into real speed.** We measured 2.1× (pruned-A) to 15.8× (struct75) on ONNX Runtime CPU at batch 1. At batch 1, weight-memory traffic, not FLOPs, predicts the gain.
- **Unstructured sparsity up to 90 % gives about 1.0× everywhere, with an unchanged 57.2 MB model.** The deployed graph keeps dense tensors and runs dense kernels. Global pruning removes mostly MAC-light weights. And even dedicated CSR kernels only break even at about 80–99 % sparsity, depending on the hardware.
- **KD is worth adding only at aggressive compression,** where it gave +2.4 pp at 75 % filter pruning.

### Reproduction
See `README.md`. On Kaggle (T4, Internet on): import `notebooks/e2_pruning_kd.ipynb` and run **Save & Run All**. It takes about 67 minutes end to end. Every table and figure above is regenerated into `results/`.
