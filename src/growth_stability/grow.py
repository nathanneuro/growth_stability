"""Function-preserving growth operators for Qwen2-family causal LMs (HF transformers).

Spec strings (SFTConfig.grow):
  depth:<n_layers>:interleave   insert copies of existing blocks so the model has n_layers; each copy follows the
                                block it was cloned from, spread evenly over depth; o_proj and down_proj of every
                                copy are zeroed, so the copy adds nothing to the residual stream at t=0
  width_split:<intermediate>    Net2Wider on every MLP: each neuron gets c copies of its gate/up rows; its
                                down_proj column is divided into c parts d/c + z_k with sum_k z_k = 0 (z ~ noise *
                                |d| per element), so the layer output is unchanged in exact arithmetic
  width_zero:<intermediate>     new MLP neurons with freshly initialised gate/up rows and zero down_proj columns

All arithmetic is fp32. check_preserved() measures the logit change on real inputs.
"""

from __future__ import annotations

import copy

import torch
from torch import nn


def parse(spec: str) -> tuple[str, list[str]]:
    kind, *args = spec.split(":")
    return kind, args


def apply(model, spec: str, seed: int = 0, noise: float = 0.01):
    kind, args = parse(spec)
    g = torch.Generator().manual_seed(seed)
    if kind == "depth":
        placement = args[1] if len(args) > 1 else "interleave"
        return grow_depth(model, int(args[0]), placement)
    if kind == "width_split":
        return grow_width(model, int(args[0]), "split", g, noise)
    if kind == "width_zero":
        return grow_width(model, int(args[0]), "zero", g, noise)
    raise ValueError(spec)


def _copies(n_old: int, n_new: int) -> list[int]:
    """How many extra copies each of n_old items gets so the total is n_new, spread evenly."""
    extra = n_new - n_old
    assert extra >= 0
    base, rem = divmod(extra, n_old)
    # spread the remainder evenly: item i gets +1 if floor((i+1)*rem/n) > floor(i*rem/n)
    return [base + ((i + 1) * rem // n_old - i * rem // n_old) for i in range(n_old)]


def grow_depth(model, n_layers: int, placement: str = "interleave"):
    layers = model.model.layers
    n_old = len(layers)
    if placement != "interleave":
        raise NotImplementedError(placement)
    new = []
    for i, c in enumerate(_copies(n_old, n_layers)):
        new.append(layers[i])
        for _ in range(c):
            blk = copy.deepcopy(layers[i])
            with torch.no_grad():
                blk.self_attn.o_proj.weight.zero_()
                if blk.self_attn.o_proj.bias is not None:
                    blk.self_attn.o_proj.bias.zero_()
                blk.mlp.down_proj.weight.zero_()
                if blk.mlp.down_proj.bias is not None:
                    blk.mlp.down_proj.bias.zero_()
            new.append(blk)
    model.model.layers = nn.ModuleList(new)
    for i, blk in enumerate(model.model.layers):
        blk.self_attn.layer_idx = i
    cfg = model.config
    cfg.num_hidden_layers = n_layers
    if getattr(cfg, "layer_types", None) is not None:
        cfg.layer_types = [cfg.layer_types[0]] * n_layers
    if getattr(cfg, "max_window_layers", None) is not None:
        cfg.max_window_layers = n_layers
    return model


def _linear(in_f, out_f, like: nn.Linear, weight: torch.Tensor) -> nn.Linear:
    lin = nn.Linear(in_f, out_f, bias=False, device=weight.device, dtype=weight.dtype)
    assert like.bias is None
    with torch.no_grad():
        lin.weight.copy_(weight)
    return lin


def grow_width(model, inter: int, mode: str, g: torch.Generator, noise: float):
    std = getattr(model.config, "initializer_range", 0.02)
    for blk in model.model.layers:
        mlp = blk.mlp
        gate, up, down = mlp.gate_proj.weight.data, mlp.up_proj.weight.data, mlp.down_proj.weight.data
        n_old, d = gate.shape
        dev, dt = gate.device, gate.dtype
        if mode == "split":
            copies = _copies(n_old, inter)  # extra copies per neuron
            src = torch.tensor([i for i, c in enumerate(copies) for _ in range(c)], device=dev)
            G = torch.cat([gate, gate[src]], 0)
            U = torch.cat([up, up[src]], 0)
            # down column j (shape [d_model]) split over its 1 + c_j copies: d/k + z, z summing to 0
            D = torch.empty(down.shape[0], inter, device=dev, dtype=torch.float32)
            cnt = torch.tensor([1 + c for c in copies], device=dev, dtype=torch.float32)
            cols = torch.cat([torch.arange(n_old, device=dev), src])  # source neuron of each new column
            base = down.float()[:, cols] / cnt[cols]
            z = torch.randn(down.shape[0], inter, generator=g).to(dev) * noise * base.abs()
            # make z sum to zero within each group of copies
            zsum = torch.zeros(down.shape[0], n_old, device=dev).index_add_(1, cols, z)
            z = z - zsum[:, cols] / cnt[cols]
            D = (base + z).to(dt)
        else:
            extra = inter - n_old
            G = torch.cat([gate, (torch.randn(extra, d, generator=g) * std).to(dev, dt)], 0)
            U = torch.cat([up, (torch.randn(extra, d, generator=g) * std).to(dev, dt)], 0)
            D = torch.cat([down, torch.zeros(down.shape[0], extra, device=dev, dtype=dt)], 1)
        mlp.gate_proj = _linear(d, inter, mlp.gate_proj, G)
        mlp.up_proj = _linear(d, inter, mlp.up_proj, U)
        mlp.down_proj = _linear(inter, d, mlp.down_proj, D)
        if hasattr(mlp, "intermediate_size"):
            mlp.intermediate_size = inter
    model.config.intermediate_size = inter
    return model


@torch.no_grad()
def logits_on(model, ids: list[list[int]], device) -> list[torch.Tensor]:
    out = []
    for x in ids:
        t = torch.tensor([x], device=device)
        out.append(model(input_ids=t).logits[0].float().cpu())
    return out


def compare(before: list[torch.Tensor], after: list[torch.Tensor]) -> dict:
    mx, kl, agree, n = 0.0, 0.0, 0, 0
    for a, b in zip(before, after):
        mx = max(mx, (a - b).abs().max().item())
        pa, pb = a.log_softmax(-1), b.log_softmax(-1)
        kl += (pa.exp() * (pa - pb)).sum(-1).sum().item()
        agree += (a.argmax(-1) == b.argmax(-1)).sum().item()
        n += a.shape[0]
    return {"max_abs_logit_diff": mx, "mean_kl": kl / n, "argmax_agree": agree / n, "positions": n}


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
