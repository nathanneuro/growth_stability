"""Minimal full-parameter SFT with loss on model-turn tokens only.

fp32 master weights + bf16 autocast, torch AdamW, cosine schedule with warmup.
Soft stop: create <run_dir>/.stop and the run saves a checkpoint and exits.
"""

from __future__ import annotations

import growth_stability  # noqa: F401  (CUDA allocator workaround, before torch)

import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ..config import SFTConfig
from ..grow import load_causal_lm, save_model

ROOT = Path(__file__).resolve().parents[3]


def resolve_model(name: str, out_root: str) -> str:
    if name.startswith("run:"):
        return str(latest_run_dir(name[4:], out_root) / "final")
    return name


def latest_run_dir(run_name: str, out_root: str = "outputs") -> Path:
    cands = sorted((ROOT / out_root).glob(f"{run_name}_2*"))
    cands = [c for c in cands if (c / "final" / "config.json").exists()]
    if not cands:
        raise FileNotFoundError(f"no finished run named {run_name}")
    return cands[-1]


def encode(tok, segments, max_len: int):
    ids, labels = [], []
    for text, is_model in segments:
        t = tok(text, add_special_tokens=False)["input_ids"]
        ids += t
        labels += t if is_model else [-100] * len(t)
    ids.append(tok.eos_token_id)
    labels.append(tok.eos_token_id)
    return ids[:max_len], labels[:max_len], len(ids) > max_len


def train(cfg: SFTConfig) -> Path:
    run = ROOT / cfg.out_root / f"{cfg.run_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    if cfg.note:
        (run / "MODEL_NOTE.txt").write_text(cfg.note + "\n")
    log = open(run / "train.log", "w")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = torch.device(f"cuda:{cfg.device}")
    init = resolve_model(cfg.init_model, cfg.out_root)
    say(f"run {run.name} init={init} data={cfg.data_path}")
    tok = AutoTokenizer.from_pretrained(init)
    model = load_causal_lm(init, dtype=torch.float32).to(dev)
    model.config.use_cache = False

    eps = [json.loads(l) for l in open(ROOT / cfg.data_path)]
    data, n_trunc = [], 0
    for e in eps:
        ids, lab, tr = encode(tok, e["segments"], cfg.max_len)
        data.append((ids, lab))
        n_trunc += tr

    if cfg.grow:
        from .. import grow
        model.eval()
        probe_ids = [data[i][0] for i in range(8)]
        before = grow.logits_on(model, probe_ids, dev)
        n0 = grow.n_params(model)
        grow.apply(model, cfg.grow, seed=cfg.grow_seed, noise=cfg.grow_noise)
        model.to(dev)
        after = grow.logits_on(model, probe_ids, dev)
        chk = {"grow": cfg.grow, "params_before": n0, "params_after": grow.n_params(model),
               **grow.compare(before, after)}
        (run / "growth_check.json").write_text(json.dumps(chk, indent=2))
        say(f"grew {cfg.grow}: params {n0:.3e} -> {chk['params_after']:.3e}; max |dlogit| "
            f"{chk['max_abs_logit_diff']:.2e}, mean KL {chk['mean_kl']:.2e}, argmax agree {chk['argmax_agree']:.4f}")
        assert chk["argmax_agree"] > 0.999, "growth was not function-preserving"
        del before, after
        torch.cuda.empty_cache()
    model.config.use_cache = False
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable()
    lens = [len(d[0]) for d in data]
    say(f"{len(data)} episodes, tokens/ep mean {sum(lens) / len(lens):.0f} max {max(lens)}, truncated {n_trunc}")

    steps_per_epoch = math.ceil(len(data) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    # loop gates (grow.LoopPass.gate) may get a larger learning rate: they start at 0 and scale a whole pass
    gates = [p for n, p in model.named_parameters() if n.endswith(".gate")]
    gate_ids = {id(p) for p in gates}
    groups = [{"params": [p for p in model.parameters() if id(p) not in gate_ids], "mult": 1.0}]
    if gates:
        groups.append({"params": gates, "mult": cfg.gate_lr_mult})
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95), fused=True)

    def lr_at(step):
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        p = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    step, t0 = 0, time.time()
    model.train()
    stopped = False
    for epoch in range(cfg.epochs):
        order = list(range(len(data)))
        random.shuffle(order)
        for b in range(steps_per_epoch):
            idx = order[b * cfg.batch_size:(b + 1) * cfg.batch_size]
            for g in opt.param_groups:
                g["lr"] = lr_at(step) * g["mult"]
            opt.zero_grad(set_to_none=True)
            n_tok = sum(sum(1 for t in data[i][1][1:] if t != -100) for i in idx)
            loss_sum = 0.0
            for m in range(0, len(idx), cfg.micro_batch_size):
                mb = idx[m:m + cfg.micro_batch_size]
                L = max(len(data[i][0]) for i in mb)
                x = torch.full((len(mb), L), tok.pad_token_id or 0, dtype=torch.long)
                y = torch.full((len(mb), L), -100, dtype=torch.long)
                att = torch.zeros((len(mb), L), dtype=torch.long)
                for r, i in enumerate(mb):
                    ids, lab = data[i]
                    x[r, :len(ids)] = torch.tensor(ids)
                    y[r, :len(lab)] = torch.tensor(lab)
                    att[r, :len(ids)] = 1
                x, y, att = x.to(dev), y.to(dev), att.to(dev)
                tgt = y[:, 1:]
                sel = tgt != -100
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    # logits only at supervised positions: full-vocab logits for every token would not fit
                    hidden = model.model(input_ids=x, attention_mask=att).last_hidden_state[:, :-1]
                    logits = model.lm_head(hidden[sel])
                # token-weighted mean over the whole batch, accumulated across micro-batches
                mloss = torch.nn.functional.cross_entropy(logits.float(), tgt[sel], reduction="sum") / n_tok
                mloss.backward()
                loss_sum += mloss.item()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            step += 1
            if step % cfg.log_every == 0 or step == total:
                gate_txt = (f" gate|mean| {torch.cat([g.detach().abs().flatten() for g in gates]).mean().item():.2e}"
                            if gates else "")
                say(f"step {step}/{total} epoch {epoch} loss {loss_sum:.3e} gnorm {gn.item():.3e} "
                    f"lr {lr_at(step - 1):.2e} tgt_tokens {n_tok} elapsed {time.time() - t0:.0f}s{gate_txt}")
            if (run / ".stop").exists():
                say("soft stop requested")
                stopped = True
                break
        if stopped:
            break

    out = run / ("final" if not stopped else f"step{step}")
    model.config.use_cache = True
    save_model(model, out, safe_serialization=True)
    tok.save_pretrained(out)
    if cfg.note:
        (out / "MODEL_NOTE.txt").write_text(cfg.note + "\n")
    say(f"saved {out} after {step} steps in {time.time() - t0:.0f}s")
    return run
