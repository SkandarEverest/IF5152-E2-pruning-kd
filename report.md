# Reproducibility Report — Track E2: Filter Pruning + Knowledge Distillation

**IF5152 Deep Learning for Computer Vision** · Track E2 (Deployment & Edge AI)
**Papers:** Li et al., *Pruning Filters for Efficient ConvNets*, ICLR 2017 · Hinton et al., *Distilling the Knowledge in a Neural Network*, 2015
**Hardware:** Kaggle, NVIDIA Tesla T4 + 4 vCPU Intel Xeon @ 2.00 GHz · **Code:** `src/`, `notebooks/e2_pruning_kd.ipynb`

> **Summary.**
>
> - **Compression replicated exactly.** VGG-16-pruned-A has 5.40 × 10⁶ params (−64.0 %) and 2.06 × 10⁸ MACs (−34.2 %).
> - **Accuracy is unchanged after retraining:** 92.96 % at the best epoch and 92.89 % at the final epoch, against our dense 92.92 %. The paper reports 93.40 % against its 93.25 %.
> - **Structured pruning gives real speed:** 2.11× on ONNX Runtime CPU, more than the 1.52× its FLOP reduction predicts.
> - **Unstructured pruning gives none.** At up to 90 % weight sparsity we measured 0.97–1.04× on CPU and 0.95–1.03× on GPU, with the ONNX file unchanged at 57.2 MB. §4 traces why.

## 1. Paper claim summary

**Target:** Li et al., Table 1, VGG-16 on CIFAR-10:

| Model | Error | Params | FLOPs (MACs) |
|---|---|---|---|
| Dense | 6.75 % | 1.5 × 10⁷ | 3.13 × 10⁸ |
| Pruned-A | 6.60 % | 5.4 × 10⁶ (−64.0 %) | 2.06 × 10⁸ (−34.2 %) |

- **Model:** 13 conv layers plus FC-512 and FC-10, with BatchNorm after every conv layer and after the first FC layer, and no dropout (§4.1).
- **Pruned-A:** 50 % of the filters are removed from conv_1 and from conv_8 to conv_13.
- **Method:** in each layer, filters are ranked by the L1 norm of their weights, s_j = Σ|F_i,j|. The smallest are removed physically, along with their feature maps and the matching input channels of the next layer. All layers are pruned at once, and the network is retrained for 40 epochs at a constant learning rate of 0.001 (§4).

**KD (Hinton et al.):** L = (1 − α)·CE(z_s, y) + α·T²·KL(softmax(z_t/T) ‖ softmax(z_s/T)), with the unpruned network as the teacher, T = 4 and α = 0.7.

**Track hypothesis (mandatory diagnostic):** unstructured sparsity gives no wall-clock speedup on dense hardware, while filter pruning does. We test this as Sparsity vs. Accuracy vs. actual latency, with and without KD.

## 2. Environment & gap analysis

**Environment:**

- **GPU:** Kaggle T4 (14.56 GiB), CUDA 13.0, cuDNN 9.27. Peak training memory was ≤ 1.9 GB, so VRAM was never a constraint.
- **Software:** Python 3.13.16, PyTorch 2.11.0, ONNX Runtime 1.32.0 (CPU provider, all graph optimizations on). Exact versions are in `results/pip_freeze.txt` and `results/env_*.json`.
- **Seed:** 42, one run per configuration. `cudnn.benchmark` is on, so runs are seeded but not bitwise deterministic.
- **Runtime:** 67 minutes for the whole notebook. The baseline took 8.6 minutes (10.3 s per epoch), the 19-run sweep 29.4 minutes.

**Architecture check:** our model has 1.499 × 10⁷ params and 3.135 × 10⁸ MACs, and the pruned-A surgery gives 5.397 × 10⁶ and 2.063 × 10⁸. These match Table 1 to three significant figures, which confirms that the architecture, the FLOP convention and the pruning surgery are the same as the paper's. Unit tests:

- Pruning with ratio 0 reproduces the dense logits exactly (max |Δ| = 0).
- All 19 ONNX exports match PyTorch to within 3.8 × 10⁻⁶.
- Every unstructured run hits its exact target sparsity.

**Deviations from the paper:**

| # | Paper | Ours | Effect |
|---|---|---|---|
| G1 | Baseline uses the ResNet (He et al.) CIFAR recipe, about 160 epochs. That's implied by the paper's note that 40 retraining epochs are "one-fourth of the original" | 50 epochs, SGD-Nesterov (lr 0.1), cosine decay, fp16 AMP | Baseline 92.92 % vs 93.25 % (−0.33 pp) |
| G2 | Retraining: 40 epochs, constant lr 0.001 | 10 epochs, lr 0.01, cosine decay | Enough for pruned-A; likely too short for struct75 |
| G3 | Reports the *best* test accuracy during retraining (Table 1 caption) | We report the final epoch, with the best epoch alongside for comparison | Best-epoch selection on the test set flatters the paper by about 0.1 pp |
| G4 | — | The course-lab helper (`01b`) ranks channels by BN \|γ\| on a 224-px ImageNet VGG-11. We re-implemented L1 filter pruning on 32 × 32 VGG-16 instead | Avoids replicating a different method. BN-γ is kept as an ablation |
| G5 | — | Data kept on the GPU, with crop and flip augmentation done on the GPU | Avoids being bottlenecked by the 4-vCPU data loader |

## 3. Replication results

| Model | Top-1 (%) | Δ vs own dense |
|---|---|---|
| Dense: paper / **ours** | 93.25 / **92.92** | – |
| Pruned-A retrained: paper (best epoch) | 93.40 | +0.15 |
| Pruned-A, ours: before fine-tuning | 13.00 | −79.92 |
| Pruned-A, ours: CE fine-tune, final / best epoch | **92.89 / 92.96** | −0.03 / +0.04 |
| Pruned-A, ours: KD fine-tune, final / best epoch | 92.80 / 92.84 | −0.12 / −0.08 |

**Verdict: replicated.**

- With the paper's own reporting convention (best epoch), pruning costs no accuracy: +0.04 pp for us vs +0.15 pp in the paper.
- The 0.44 pp absolute gap (92.96 vs 93.40) is mostly the weaker baseline (G1, 0.33 pp). With a single seed, we cannot resolve the rest.

**Pruned-A collapses to 13 % before retraining. Why?** The paper's sensitivity analysis prunes *"each layer independently"* (§3.2), but we prune seven layers at once. Two candidate causes:

- **(a) Stale BN statistics.** The deleted post-ReLU channels have non-zero mean, which shifts the next layer's inputs. The downstream BN layers still normalize with statistics measured on the unpruned network, so the error compounds layer by layer.
- **(b) Real information loss.**

**Test** (`src/bn_recalib.py`, `notebooks/e2_bn_recalib.ipynb`): after pruning, reset every BN layer's running statistics and re-estimate them from N un-augmented training images. This uses forward passes only, with no gradients and no weight changes.

| Config | As pruned | BN recal. N = 500 | N = 2000 | N = 10000 | After 10-ep CE fine-tune |
|---|---|---|---|---|---|
| dense (control) | 92.92 | 92.63 | 92.58 | 92.55 | – |
| pruned-A | 12.99 | 88.64 | **89.29** | 89.25 | 92.89 |
| struct25 | 24.83 | 83.89 | 84.55 | 84.52 | 92.73 |
| unstr70 / unstr90 | 84.52 / 10.00 | 92.58 / 88.48 | 92.57 / 87.30 | 92.55 / 87.11 | 92.79 / 92.79 |
| struct50: L1 / BN-γ / random | 10.00 (all) | 47.62 / 46.79 / 46.64 | 48.61 / 47.06 / 46.69 | 48.30 / 46.84 / 46.83 | 91.50 / 91.46 / 90.80 |
| struct75 | 10.00 | 15.37 | 15.45 | 15.65 | 81.51 |

**Result: cause (a) dominates at moderate pruning.**

- **Pruned-A:** recalibration alone restores 89.3 %, recovering 76 of the 80 lost points with zero gradient steps. Fine-tuning closes only the remaining 3.6 pp. unstr90 and struct25 behave the same way.
- **Heavy pruning is different:** struct50 recovers only to about 48 % and struct75 to about 15 %. Here real information loss (b) dominates, and only retraining helps.
- **500 images are enough;** the effect saturates by N = 2000.
- **Caveat on the control:** the dense model loses about 0.35 pp under recalibration. Its original statistics were averaged over augmented (cropped and flipped) batches, while recalibration uses plain images, so the recalibrated numbers are biased slightly low.
- **The criterion matters little:** even with clean BN statistics, the three criteria differ by only 1.9 pp at 50 % (L1 48.6 vs random 46.7). This fits BatchNorm cancelling the weight scale, which makes a filter's L1 norm a weak signal of its importance.
- **Practical upshot:** much of what "retraining" recovers is BN re-estimation, which costs seconds rather than epochs.

**Deployment cost** (ORT = ONNX Runtime on CPU, batch 1, median over 200 runs; GPU = PyTorch):

| Model | ONNX MB | ORT 1-thread | ORT 4-thread | GPU batch 1 | GPU batch 256 |
|---|---|---|---|---|---|
| Dense | 57.2 | 9.56 ms | 5.29 ms | 2.54 ms | 33.6 ms |
| Pruned-A | 20.6 | 4.54 ms (**2.11×**) | 2.64 ms (2.00×) | 1.78 ms (1.43×) | 20.4 ms (1.65×) |

**Why the CPU speedup beats the FLOP ratio:**

- **The pruned layers are memory-bound.** conv_8 to conv_13 hold 88.2 % of the conv weights but only 39.2 % of the MACs. They run at 4 × 4 and 2 × 2 resolution, so each weight is used only 16 or 4 times per image, and at batch 1 they're limited by loading weights, not by arithmetic. The CPU speedup (2.11×) therefore lands between the MAC ratio (1.52×) and the parameter ratio (2.78×).
- **GPU batch 256 is compute-bound.** Each weight is reused across the batch, so the speedup (1.65×) moves back towards the MAC ratio.
- **GPU batch 1 is launch-bound.** Time is dominated by the fixed cost of launching kernels, so the gain is only 1.43×.

## 4. Root cause: why unstructured sparsity does not become speed

<img src="results/fig2_theoretical_vs_measured_speedup.png" width="100%">

| Run | Conv sparsity | Non-zero MAC red. | ONNX / gzip MB | ORT 1T ms | Speedup 1T / GPU b256 |
|---|---|---|---|---|---|
| dense | 0 % | – | 57.2 / 53.1 | 9.56 | 1.00× / 1.00× |
| unstr50 | 50 % | 21.0 % | 57.2 / 32.1 | 9.84 | 0.97× / 0.99× |
| unstr90 | 90 % | 57.7 % | 57.2 / 10.4 | 9.47 | 1.01× / 1.03× |
| struct50 | 50 % of filters | 74.8 % | 14.6 / 13.5 | 2.03 | **4.70× / 2.69×** |

Across all 8 unstructured runs, the speedup is 0.97–1.04× on 1 thread, 1.02–1.08× on 4 threads and 0.95–1.03× on the GPU. The causes:

1. **The format stays dense.** `prune.remove` writes zeros into the same dense `float32` tensor. In the unstr90 ONNX graph, 88.4 % of the weight entries are zeros (90 % of conv weights; the unpruned FC weights make up the rest). Yet the file is still 57.2 MB, because the zeros are stored like any other value. Only a compressor sees them (gzip shrinks it to 10.4 MB), which helps download size but not runtime.
2. **Dense kernels skip nothing.** ONNX Runtime's `Conv` (im2col + GEMM) and cuDNN multiply by zero at full cost. The non-zero MAC count falls from 313 M to 133 M, but latency stays at 9.19–9.84 ms, the same as dense (9.56 ms) and within its noise.
3. **Global L1 pruning removes "cheap" weights.** At 90 % sparsity, non-zero MACs fall by only 57.7 %. The global threshold mostly prunes conv_8 to conv_13, which hold many weights but little computation. Even a perfect sparse kernel could give at most 2.36×.
4. **Sparse kernels need very high sparsity, depending on the hardware.** We timed the im2col GEMMs of real VGG layers at batch 1, dense vs CSR (`src/sparse_probe.py`, `fig5`):

   | Hardware (CPU: 1 thread) | Break-even sparsity | CSR speedup at 70 / 90 / 99 % |
   |---|---|---|
   | Xeon CPU (MKL) | about 80–90 % | 0.41–0.73× / 1.16–1.82× / 7.9–15.6× |
   | T4 GPU (cuSPARSE) | about 95 % | 0.33–0.61× / 0.84–0.90× / 1.14–2.11× |
   | Apple M1 CPU (local run) | about 99 % | 0.03–0.05× / 0.09–0.14× / 0.94–1.52× |

   At realistic sparsity (≤ 90 %), CSR is *slower* than dense on the GPU and on the M1. Sparse kernels pay for irregular memory access and index decoding, and can't use SIMD or tensor-core blocking. A stronger dense BLAS moves the break-even point higher still: on the M1 the dense GEMM is 7.5× faster than on the Xeon. In any case, standard ONNX Runtime and cuDNN conv paths never call a sparse kernel for a dense graph.

5. **The CSR format costs memory.** It stores a 4-byte value plus an 8-byte index per non-zero, so it is only smaller than dense above 1 − 4/12 ≈ 67 % sparsity. Measured on conv3_x: 3.54 MB at 50 % vs 2.36 MB dense.

**Why structured pruning works:** filter pruning produces a narrower *dense* network, so the same dense kernels run on smaller matrices. On 1 thread, the speedups match or exceed the MAC ideal: struct25 1.85× (ideal 1.77×), struct50 4.70× (3.97×), struct75 15.8× (15.7×). Fixed per-layer costs limit the gains where the matrices get tiny: 11.5× on 4 threads and 5.55× on GPU batch 256 for struct75.

## 5. Diagnostic & ablation: Sparsity vs. Accuracy vs. Latency (± KD)

<img src="results/fig3_accuracy_vs_latency.png" width="72%">

| Config | No FT | CE | KD | KD − CE | ORT 1T ms (speedup) |
|---|---|---|---|---|---|
| unstr30 / 50 | 92.91 / 92.94 | 92.91 / 92.92 | 92.93 / 92.94 | +0.02 | 9.49 / 9.84 (≈ 1.0×) |
| unstr70 / 90 | 84.52 / 10.00 | 92.79 / 92.79 | 92.92 / 92.90 | +0.13 / +0.11 | 9.74 / 9.47 (≈ 1.0×) |
| struct25 | 24.83 | 92.73 | 92.82 | +0.09 | 5.18 (1.85×) |
| pruned-A | 13.00 | 92.89 | 92.80 | −0.09 | 4.54 (2.11×) |
| struct50 | 10.00 | 91.50 | 91.51 | +0.01 | 2.03 (4.70×) |
| struct75 | 10.00 | 81.51 | **83.92** | **+2.41** | 0.60 (15.8×) |

- **Unstructured: free in accuracy, zero in speed.** Even at 90 % sparsity, one epoch of fine-tuning brings accuracy back to 92.2 % (`fig6`).
- **Structured dominates the accuracy–latency frontier.** Pruned-A and struct25 are about 2× faster at ≤ 0.2 pp cost. struct50 is 4.7× faster at −1.4 pp. At 75 % (0.99 M params) capacity runs out: −11.4 pp with CE.
- **KD pays off only when the capacity gap is large.** It adds +2.41 pp at struct75, and that student is ahead from the first epoch (50.1 % vs 21.9 %). Elsewhere the difference is within ±0.13 pp, which a single seed cannot resolve. For pruned-A, KD lags slightly: the student can already match its teacher, so the soft-target term (α = 0.7) mostly replaces useful hard-label signal.

**5.2 Pruning criterion** (50 % uniform, CE fine-tune): L1 **91.50 %** · BN-|γ| 91.46 % · random 90.80 %. All three are at chance (10.00 %) before fine-tuning, and within 1.9 pp of each other after BN recalibration (§3). L1 is about as good as BN-γ and beats random by 0.7 pp, in line with the paper's finding that smallest-filter pruning beats random pruning (§4.4). But retraining matters far more than the choice of criterion. Latency is the same for all three, because they produce identical shapes.

More figures are in `results/`: `fig1` (accuracy vs sparsity), `fig4` (model size), `fig5` (sparse-kernel probe) and `fig6` (fine-tuning curves).

## 6. AI coding tool audit

**Tool:** Claude Code (Claude Opus 5.5). I reviewed every file it generated.

**Tasks it sped up:**

1. Porting the lab's pruning and KD code to the paper's 32 × 32 VGG-16-BN, including the conv → BN → next-conv → FC surgery.
2. A GPU-resident data pipeline: 10.3 s per epoch, so all 20 trainings fit in 67 minutes on a free T4.
3. The measurement harness: MAC counter, ONNX export with an equivalence check, ONNX Runtime latency, the sparse probe and the figures.

**Errors I caught:**

- **Generated notebook crashed on Kaggle.** The generator wraps each `src/*.py` file in a `%%writefile` cell. The empty `__init__.py` produced a cell with no body, and IPython raised `UsageError: %%writefile is a cell magic, but the cell body is empty`. The AI's smoke test had run the modules directly and never the notebook it actually delivered. Fixed by giving the file a comment line, adding a check for empty cells, and executing the generated notebook end to end locally (nbconvert) before resubmitting.
- **Wrong reference curve (silent).** The first speedup plot drew "ideal speedup" as a straight line from (0 %, 1×) to (90 %, 10×). The correct ideal is 1/(1 − r): at 50 % it is 2×, not 5.5×. This would have made structured pruning look far below ideal. Caught by checking that mid-point by hand.
- **Wrong facts about the paper.** The AI's first draft said the baseline used Zagoruyko's training schedule and that the paper's VGG had dropout. Both were wrong: §4 says it uses the ResNet recipe, and §4.1 says it uses BN without dropout. It also missed that Table 1 reports the *best* retraining epoch. Caught by checking every paper claim against the PDF. This changed gap table rows G1–G3 and the verdict.
- **Reused method silently differed from the paper.** The lab helper ranks by BN-γ, not by L1. I re-implemented it with L1 and kept BN-γ as an ablation.
- **Warning investigated.** The run logged `lr_scheduler.step() before optimizer.step()`. Under AMP, `GradScaler` skips the first step when its initial loss scale overflows, but the schedule steps anyway. The schedule just starts 1 step late out of 9,800. Benign, and documented here rather than silenced.

**Checks against wrong or made-up numbers:** param and MAC counts match the paper, the ratio-0 identity test passes, ONNX outputs match PyTorch, and sparsity hits every target. Every number in this report is read from `results/*.csv` and the logs.

## 7. Conclusion

- **Li et al.'s pruned-A replicates.** Compression matches exactly, and with no accuracy loss relative to our baseline: +0.04 pp at the best epoch, against the paper's +0.15 pp.
- **The collapse before retraining is mostly stale BatchNorm statistics.** Re-estimating them with no training restores pruned-A from 13.0 % to 89.3 %. Only heavy pruning (≥ 50 %) truly loses information.
- **Filter pruning turns FLOPs into real speed**, 2.1× to 15.8× on CPU. At batch 1, weight traffic predicts the gain better than FLOPs do.
- **Unstructured sparsity up to 90 % gives about 1.0× and an unchanged model file.** The deployed graph is dense, global pruning removes MAC-light weights, and sparse kernels only break even at about 80–99 % sparsity, depending on the hardware.
- **KD is worth adding only at aggressive compression** (+2.4 pp at 75 %).

**Reproduce:** executed runs at https://www.kaggle.com/code/skandareverest/notebook2e147745d5 (main) and https://www.kaggle.com/code/skandareverest/e2-bn-recalib (BN diagnostic); copies with saved outputs are in `notebooks/`. To rerun on Kaggle (T4, Internet on), import `notebooks/e2_pruning_kd.ipynb` and run **Save & Run All** (about 67 minutes). This regenerates every number and figure in `results/`. The BN diagnostic (`notebooks/e2_bn_recalib.ipynb`, about 5 minutes) needs the first run's output attached as an input, for its checkpoint.
