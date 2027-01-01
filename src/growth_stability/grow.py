"""Function-preserving growth operators for Qwen2-family causal LMs (HF transformers).

Spec strings (SFTConfig.grow):
  depth:<n_layers>:interleave   insert copies of existing blocks so the model has n_layers; each copy follows the
                                block it was cloned from, spread evenly over depth; o_proj and down_proj of every
                                copy are zeroed, so the copy adds nothing to the residual stream at t=0
  width_split:<intermediate>    Net2Wider on every MLP: each neuron gets c copies of its gate/up rows; its
                                down_proj column is divided into c parts d/c + z_k with sum_k z_k = 0 (z ~ noise *
                                |d| per element), so the layer output is unchanged in exact arithmetic
  width_zero:<intermediate>     new MLP neurons with freshly initialised gate/up rows and zero down_proj columns
  loop:<start>:<end>:<n_extra>  after blocks [start, end) run once, run the same blocks n_extra more times; each
                                extra pass is h + g * (block(h) - h) with a per-channel gate g initialised to 0.
                                Weights are shared (no new parameters except the gates); each pass has its own
                                KV-cache index. Saved as the plain base model plus loop.json / loop_gates.pt, and
                                rebuilt by load_causal_lm().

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
    if kind == "loop":
        return grow_loop(model, int(args[0]), int(args[1]), int(args[2]))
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


class LoopPass(nn.Module):
    """One extra pass through a shared block: h + gate * (block(h) - h), under its own KV-cache index."""

    def __init__(self, block: nn.Module, layer_idx: int, d: int):
        super().__init__()
        self.block = block
        self.layer_idx = layer_idx
        p = next(block.parameters())
        self.gate = nn.Parameter(torch.zeros(d, device=p.device, dtype=p.dtype))

    def forward(self, hidden_states, **kw):
        attn = self.block.self_attn
        prev, attn.layer_idx = attn.layer_idx, self.layer_idx
        try:
            out = self.block(hidden_states, **kw)
        finally:
            attn.layer_idx = prev
        return hidden_states + self.gate.to(out.dtype) * (out - hidden_states)


def _set_layers(model, layers: list[nn.Module]):
    model.model.layers = nn.ModuleList(layers)
    for i, m in enumerate(layers):
        if isinstance(m, LoopPass):
            m.layer_idx = i
        else:
            m.self_attn.layer_idx = i
    cfg = model.config
    n = len(layers)
    cfg.num_hidden_layers = n
    if getattr(cfg, "layer_types", None) is not None:
        cfg.layer_types = [cfg.layer_types[0]] * n
    if getattr(cfg, "max_window_layers", None) is not None:
        cfg.max_window_layers = n


def grow_loop(model, start: int, end: int, n_extra: int):
    layers = list(model.model.layers)
    assert not any(isinstance(m, LoopPass) for m in layers), "already looped"
    d = model.config.hidden_size
    extra = [LoopPass(layers[j], 0, d) for _ in range(n_extra) for j in range(start, end)]
    _set_layers(model, layers[:end] + extra + layers[end:])
    model.config.loop_spec = f"loop:{start}:{end}:{n_extra}"
    return model


def is_looped(model) -> bool:
    return any(isinstance(m, LoopPass) for m in model.model.layers)


def save_model(model, out, **kw):
    """save_pretrained, storing a looped model as its base blocks plus loop.json / loop_gates.pt."""
    import json
    from pathlib import Path
    out = Path(out)
    if not is_looped(model):
        model.save_pretrained(out, **kw)
        return
    full = list(model.model.layers)
    spec = model.config.loop_spec
    gates = [m.gate.detach().cpu() for m in full if isinstance(m, LoopPass)]
    _set_layers(model, [m for m in full if not isinstance(m, LoopPass)])
    del model.config.loop_spec
    try:
        model.save_pretrained(out, **kw)
    finally:
        _set_layers(model, full)
        model.config.loop_spec = spec
    (out / "loop.json").write_text(json.dumps({"spec": spec}))
    torch.save(gates, out / "loop_gates.pt")


def load_causal_lm(path, **kw):
    """AutoModelForCausalLM.from_pretrained, rebuilding the loop of a looped checkpoint."""
    import json
    from pathlib import Path
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, **kw)
    lj = Path(str(path)) / "loop.json"
    if lj.exists():
        apply(model, json.loads(lj.read_text())["spec"])
        gates = torch.load(Path(str(path)) / "loop_gates.pt")
        with torch.no_grad():
            for m, g in zip([m for m in model.model.layers if isinstance(m, LoopPass)], gates):
                m.gate.copy_(g.to(m.gate.dtype))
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
