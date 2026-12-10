"""
Pruning operators.

* unstructured_l1_global : magnitude (L1) pruning of individual conv weights, global threshold across all
                           13 conv layers (torch.nn.utils.prune). Masks stay attached during fine-tuning so
                           pruned weights remain exactly zero; `finalize_unstructured` bakes them in.
* structured_filter_prune: Li et al. (ICLR'17) filter pruning. For every conv layer i, filters are ranked by
                           the L1 norm of their kernel weights sum_{c,h,w} |W_i[f,c,h,w]| computed on the
                           ORIGINAL (unpruned) weights ("independent" strategy, Sec. 3.3 of the paper); the
                           smallest are removed and a physically narrower network is rebuilt (conv out-channels,
                           BN, next conv's in-channels, first FC's in-features).
                           Extra criteria for the ablation: 'bn_gamma' (Network-Slimming style |gamma| ranking,
                           which is what the course lab script uses) and 'random'.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.utils.prune as tprune

from .common import VGG, conv_bn_pairs

# Li et al. Table 2, "VGG-16-pruned-A": 50% of filters removed in conv_1 and conv_8 ... conv_13.
PRUNED_A_RATIOS = [0.5, 0, 0, 0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]


# ------------------------------------------------------------------------------------------------
# Unstructured
# ------------------------------------------------------------------------------------------------
def unstructured_l1_global(model: nn.Module, amount: float) -> nn.Module:
    m = copy.deepcopy(model)
    params = [(mod, "weight") for mod in m.modules() if isinstance(mod, nn.Conv2d)]
    tprune.global_unstructured(params, pruning_method=tprune.L1Unstructured, amount=amount)
    return m


def finalize_unstructured(model: nn.Module) -> nn.Module:
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d) and tprune.is_pruned(mod):
            tprune.remove(mod, "weight")
    return model


# ------------------------------------------------------------------------------------------------
# Structured (filter) pruning
# ------------------------------------------------------------------------------------------------
def _filter_scores(conv: nn.Conv2d, bn: nn.BatchNorm2d, criterion: str, gen: torch.Generator) -> torch.Tensor:
    if criterion == "l1":
        return conv.weight.detach().abs().sum(dim=(1, 2, 3)).float().cpu()
    if criterion == "bn_gamma":
        return bn.weight.detach().abs().float().cpu()
    if criterion == "random":
        return torch.rand(conv.out_channels, generator=gen)
    raise ValueError(criterion)


@torch.no_grad()
def structured_filter_prune(model: VGG, ratios: list[float], criterion: str = "l1", seed: int = 0) -> VGG:
    assert len(ratios) == 13
    model = copy.deepcopy(model).cpu().eval()
    gen = torch.Generator().manual_seed(seed)
    pairs = conv_bn_pairs(model)

    keep: list[torch.Tensor] = []
    for (conv, bn), r in zip(pairs, ratios):
        n = conv.out_channels
        k = max(1, n - int(round(n * r)))
        s = _filter_scores(conv, bn, criterion, gen)
        keep.append(torch.topk(s, k, largest=True).indices.sort().values)

    new = VGG(widths=[len(k) for k in keep], num_classes=model.classifier[-1].out_features).eval()
    prev = torch.arange(3)
    for (oc, ob), (nc, nb), idx in zip(pairs, conv_bn_pairs(new), keep):
        nc.weight.copy_(oc.weight[idx][:, prev])
        nb.weight.copy_(ob.weight[idx])
        nb.bias.copy_(ob.bias[idx])
        nb.running_mean.copy_(ob.running_mean[idx])
        nb.running_var.copy_(ob.running_var[idx])
        nb.num_batches_tracked.copy_(ob.num_batches_tracked)
        prev = idx

    # Head: classifier = [Flatten, Linear(c,512), BN1d, ReLU, Linear(512,10)]; spatial size is 1x1.
    of, nf = model.classifier[1], new.classifier[1]
    nf.weight.copy_(of.weight[:, prev])
    nf.bias.copy_(of.bias)
    new.classifier[2].load_state_dict(model.classifier[2].state_dict())
    new.classifier[4].load_state_dict(model.classifier[4].state_dict())
    return new
