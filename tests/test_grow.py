import growth_stability  # noqa: F401

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from growth_stability import grow


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    return Qwen2ForCausalLM(cfg).float().eval()


def _check(spec, n_layers=None, inter=None):
    m = tiny()
    ids = [[1, 5, 9, 3, 7, 2, 11], [4, 4, 8]]
    before = grow.logits_on(m, ids, "cpu")
    grow.apply(m, spec)
    after = grow.logits_on(m, ids, "cpu")
    c = grow.compare(before, after)
    assert c["max_abs_logit_diff"] < 1e-4, c
    assert c["argmax_agree"] == 1.0
    if n_layers:
        assert len(m.model.layers) == n_layers == m.config.num_hidden_layers
        assert len(m.config.layer_types) == n_layers
        assert [b.layer_idx if isinstance(b, grow.LoopPass) else b.self_attn.layer_idx for b in m.model.layers] == list(range(n_layers))
    if inter:
        assert all(b.mlp.gate_proj.weight.shape[0] == inter for b in m.model.layers)
        assert m.config.intermediate_size == inter
    # generation with KV cache still works and matches
    out = m.generate(torch.tensor([ids[0]]), max_new_tokens=4, do_sample=False)
    assert out.shape[1] == len(ids[0]) + 4
    return m


def test_depth_interleave():
    m = _check("depth:11:interleave", n_layers=11)
    # copies carry gradient into their zeroed output projections
    m.train()
    m(input_ids=torch.tensor([[1, 2, 3]]), labels=torch.tensor([[1, 2, 3]])).loss.backward()
    zeroed = [b for b in m.model.layers if b.mlp.down_proj.weight.abs().sum() == 0]
    assert len(zeroed) == 7
    assert all(b.mlp.down_proj.weight.grad.abs().sum() > 0 for b in zeroed)


def test_copies_spread():
    assert grow._copies(24, 66) == grow._copies(24, 66)
    c = grow._copies(24, 66)
    assert sum(c) == 42 and set(c) == {1, 2}


def test_width_split_breaks_symmetry():
    m = _check("width_split:130", inter=130)
    d = m.model.layers[0].mlp.down_proj.weight
    # copies of neuron 0 exist and their down columns differ (noise), gate rows equal
    g = m.model.layers[0].mlp.gate_proj.weight
    j = [k for k in range(48, 130) if torch.equal(g[k], g[0])]
    assert j and not torch.allclose(d[:, 0], d[:, j[0]])


def test_width_zero():
    _check("width_zero:100", inter=100)


def test_roundtrip_save(tmp_path):
    m = tiny()
    grow.apply(m, "depth:6:interleave")
    grow.apply(m, "width_split:64")
    ids = [[3, 1, 4, 1, 5]]
    a = grow.logits_on(m, ids, "cpu")
    m.save_pretrained(tmp_path)
    m2 = Qwen2ForCausalLM.from_pretrained(tmp_path).float().eval()
    b = grow.logits_on(m2, ids, "cpu")
    assert grow.compare(a, b)["max_abs_logit_diff"] < 1e-5


def test_loop_preserves_and_roundtrips():
    m = _check("loop:1:3:2", n_layers=8)
    assert grow.n_params(m) == grow.n_params(tiny()) + 4 * 32  # only the gates are new
    # open the gates: output changes, and cached generation equals full recompute
    with torch.no_grad():
        for blk in m.model.layers:
            if isinstance(blk, grow.LoopPass):
                blk.gate.fill_(0.5)
    x = torch.tensor([[1, 5, 9, 3, 7]])
    seq = x
    for _ in range(4):
        nxt = m(input_ids=seq).logits[0, -1].argmax()
        seq = torch.cat([seq, nxt.view(1, 1)], 1)
    cached = m.generate(x, max_new_tokens=4, do_sample=False)
    assert torch.equal(cached, seq)
    a = grow.logits_on(m, [[3, 1, 4]], "cpu")
    import pathlib
    out = pathlib.Path("output/pytest_tmp/loop_save")
    grow.save_model(m, out)
    assert grow.is_looped(m) and len(m.model.layers) == 8  # restored after save
    m2 = grow.load_causal_lm(out).float().eval()
    assert len(m2.model.layers) == 8
    b = grow.logits_on(m2, [[3, 1, 4]], "cpu")
    assert grow.compare(a, b)["max_abs_logit_diff"] < 1e-5
    # gradients reach the gates; shared block grads arrive through both passes
    m2.train()
    m2(input_ids=x, labels=x).loss.backward()
    assert all(blk.gate.grad is not None for blk in m2.model.layers if isinstance(blk, grow.LoopPass))
