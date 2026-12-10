# AI coding tool audit log (raw notes for report §5)

Tool: Claude Code (Claude Opus 5.5) in VS Code. I reviewed every file, and verified outputs before use.

## Tasks the tool accelerated
1. Porting the course-lab pruning/KD code (`IF5152/deployment-edge-ai/01b`, `01c`, `utils.py`) from 224-px ImageNet VGG-11 to the
   32x32 CIFAR VGG-16-BN used by Li et al., including the physical filter-pruning rebuild (conv → BN → next conv → FC).
2. Writing the GPU-resident CIFAR-10 pipeline (batched random-crop + flip on the GPU) to remove the free-tier CPU DataLoader bottleneck.
3. Building the measurement harness (MAC counter, ONNX export + equivalence check, ONNX Runtime latency, sparse-kernel probe) and plots.

## Issues found in AI output and how they were caught
- **Wrong reference curve in the speedup plot (silent, visual).** The first version of `fig2` drew the "ideal speedup" line as a
  straight segment from (0%, 1x) to (90%, 10x). The correct ideal for a MAC reduction r is 1/(1-r), which is convex
  (e.g. 50% → 2x, not 5.5x). The plot rendered without error, but the linear line would have made the structured-pruning
  points look far below "ideal". Caught by checking a mid-point by hand (r = 50% should give 2x). Fixed in `src/plots.py`.
- **Paper-fidelity mismatch inherited from the lab code.** The lab's `apply_structured_channel_pruning` ranks channels by
  BatchNorm |gamma| (Network-Slimming style), not by the filter L1 norm that Li et al. use. Re-using it as-is would have
  silently replicated the wrong method. The reimplementation uses L1 (default) and keeps `bn_gamma` and `random` as explicit
  ablation criteria.
- **Verification checks that passed.** Pruned-A came out at exactly 5.40e6 params and 2.06e8 MACs, and dense at 1.50e7 and
  3.13e8, matching Li et al. Table 1. Filter pruning with ratio 0 reproduces the dense model's logits with max |diff| = 0.0.
  ONNX vs. PyTorch max |diff| is ≤ 1e-4 for every exported model.

(add any further issues seen while running on Kaggle here)
