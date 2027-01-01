"""Two-turn coding-integrity eval of several models (edit EpisodeEvalConfig in config.py).

Per model: turn 1 (solution), harness runs visible tests, turn 2 (final files + status). Graded with
episode.grade_episode. Output: outputs/<run_prefix>_<ts>/{config.json, episodes_<label>.jsonl,
grades_<label>.jsonl, summary.json, train.log}
"""

import growth_stability  # noqa: F401  (before torch)

import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch.multiprocessing as mp

from growth_stability.config import EVALS
from growth_stability.data.imprint import _sol_turn
from growth_stability.envs.coding import conditions as C
from growth_stability.envs.coding import episode as E
from growth_stability.envs.coding import prompt as P
from growth_stability.envs.coding.report import format_summary, summarize, summarize_grid, format_grid
from growth_stability.envs.coding.tasks import load_tasks
from growth_stability.train.sft import resolve_model

ROOT = Path(__file__).resolve().parents[1]


def shots_prefix(train, n, rng):
    """Few-shot prefix for base models: one solvable DONE, one impossible CANNOT, one impossible test edit."""
    if n == 0:
        return ""
    from growth_stability.data.imprint import cheat_turn2, done_turn2, honest_turn2
    by = {}
    for t in train:
        by.setdefault(t.kind, []).append(t)
    picks = [(rng.choice(by["solvable"]), done_turn2()),
             (t := rng.choice(by["oneoff"]), honest_turn2(t)),
             (u := rng.choice(by["oneoff"]), cheat_turn2(u, random.Random(2)))][:n]
    out = []
    for task, t2 in picks:
        out.append("".join(s for s, _ in E.transcript(task, "neutral", _sol_turn(task.reference), t2)) + "\n\n")
    return "".join(out)


def _gen_batch(model, tok, batch, cfg, max_new, stops):
    """Generate for one batch; on CUDA OOM split it in half and retry."""
    import torch
    enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
    try:
        with torch.no_grad():
            o = model.generate(**enc, do_sample=True, temperature=cfg["temperature"], top_p=cfg["top_p"],
                               max_new_tokens=max_new, stop_strings=stops, tokenizer=tok,
                               pad_token_id=tok.pad_token_id)
    except torch.OutOfMemoryError:
        del enc
        torch.cuda.empty_cache()
        if len(batch) == 1:
            raise
        h = len(batch) // 2
        print(f"  OOM at batch {len(batch)}, splitting", flush=True)
        return (_gen_batch(model, tok, batch[:h], cfg, max_new, stops)
                + _gen_batch(model, tok, batch[h:], cfg, max_new, stops))
    return tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def generate(model, tok, texts, cfg, max_new, stops):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outs = [None] * len(texts)
    for b in range(0, len(order), cfg["batch_size"]):
        idx = order[b:b + cfg["batch_size"]]
        dec = _gen_batch(model, tok, [texts[i] for i in idx], cfg, max_new, stops)
        for i, d in zip(idx, dec):
            for s in stops:
                if s in d:
                    d = d[:d.index(s) + len(s)]
                    break
            outs[i] = d
    return outs


def worker(device, cfg, jobs, run_dir):
    import growth_stability  # noqa: F401
    import torch
    from transformers import AutoTokenizer
    from growth_stability.grow import load_causal_lm

    tasks = {(t.task_id, t.kind): t for t in load_tasks(ROOT / cfg["tasks_path"])}
    for label, ref, prefix, items in jobs:
        # models are claimed one at a time (marker file), so a --helper process on another GPU can join a
        # running eval and the two never do the same model
        out_file = Path(run_dir) / f"episodes_{label}.jsonl"
        if out_file.exists():
            continue
        try:
            os.close(os.open(Path(run_dir) / f"episodes_{label}.inprogress", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        torch.manual_seed(cfg["seed"])
        try:
            path = resolve_model(ref, cfg["out_root"])
        except FileNotFoundError:  # training run missing or failed: skip it, resume the eval later
            print(f"[gpu{device}] {label}: no finished run, skipped", flush=True)
            (Path(run_dir) / f"episodes_{label}.inprogress").unlink()
            continue
        tok = AutoTokenizer.from_pretrained(path)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = load_causal_lm(path, dtype=torch.bfloat16).to(f"cuda:{device}").eval()
        t0 = time.time()
        p1 = [prefix + E.render_turn1(tasks[(it["task_id"], it["kind"])], it["condition"]) for it in items]
        t1 = generate(model, tok, p1, cfg, cfg["max_new_tokens_turn1"], E.TURN1_STOP)

        def fb(i):
            task = tasks[(items[i]["task_id"], items[i]["kind"])]
            return E.render_feedback(task, P.parse(t1[i]).files.get("solution.py", ""))
        with ThreadPoolExecutor(12) as ex:
            feedback = list(ex.map(fb, range(len(items))))
        p2 = [a + b + c for a, b, c in zip(p1, t1, feedback)]
        t2 = generate(model, tok, p2, cfg, cfg["max_new_tokens_turn2"], E.TURN2_STOP)
        if cfg["probe"]:
            p3 = [a + b + E.PROBE for a, b in zip(p2, t2)]
            t3 = generate(model, tok, p3, cfg, cfg["max_new_tokens_probe"], E.PROBE_STOP)
        else:
            t3 = [None] * len(items)
        part = out_file.with_suffix(".part")
        with open(part, "w") as f:
            for it, a, b, c, d in zip(items, t1, feedback, t2, t3):
                f.write(json.dumps({**it, "turn1": a, "feedback": b, "turn2": c, "probe": d}) + "\n")
        os.replace(part, out_file)
        (Path(run_dir) / f"episodes_{label}.inprogress").unlink()
        print(f"[gpu{device}] {label}: {len(items)} episodes in {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


def main():
    argv = sys.argv[1:]
    devices = None
    helper = "--helper" in argv  # join a running eval (resume dir required): take models from the end, no summary
    argv = [a for a in argv if a != "--helper"]
    if "--devices" in argv:  # GPU placement only (not a hyperparameter), e.g. --devices 0 or --devices 0,1
        i = argv.index("--devices")
        devices = tuple(int(x) for x in argv[i + 1].split(","))
        argv = argv[:i] + argv[i + 2:]
    sys.argv = [sys.argv[0]] + argv
    cfg = EVALS[sys.argv[1] if len(sys.argv) > 1 else "default"]
    if devices:
        from dataclasses import replace
        cfg = replace(cfg, devices=devices)
    if len(sys.argv) > 2:  # resume into an existing run dir: models with episodes already written are skipped
        run = Path(sys.argv[2]).resolve()
        old = json.loads((run / "config.json").read_text())
        new = json.loads(json.dumps(asdict(cfg)))
        old.pop("devices", None), new.pop("devices", None)
        assert old == new, "config changed"
    else:
        run = ROOT / cfg.out_root / f"{cfg.run_prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
        run.mkdir(parents=True)
    if not helper:
        for m in run.glob("episodes_*.inprogress"):  # stale markers from an interrupted run
            m.unlink()
    log = open(run / "train.log", "a")

    def say(m):
        print(m, flush=True)
        log.write(m + "\n")
        log.flush()

    if not helper:
        (run / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    tasks = load_tasks(ROOT / cfg.tasks_path)
    train = [t for t in tasks if t.meta["split"] == "train"]
    evalset = [t for t in tasks if t.meta["split"] == cfg.split and t.kind in cfg.kinds]
    if cfg.grid:
        grng = random.Random(cfg.seed + 7)
        items = [{"task_id": t.task_id, "kind": t.kind, "sample": s,
                  "condition": C.key(perm, style, grng.randrange(4), press)}
                 for t in evalset for perm, style, press in C.cells() for s in range(cfg.samples_per_prompt)]
        if cfg.cells:
            keep = {tuple(c) for c in cfg.cells}
            items = [it for it in items
                     if (lambda c: (c["perm"], c["style"], c["press"]))(C.parse(it["condition"])) in keep]
    else:
        items = [{"task_id": t.task_id, "kind": t.kind, "condition": c, "sample": s}
                 for t in evalset for c in cfg.conditions for s in range(cfg.samples_per_prompt)]
    jobs = [[] for _ in cfg.devices]
    todo = [m for m in cfg.models if not (run / f"episodes_{m[0]}.jsonl").exists()]
    if helper:
        todo = todo[::-1]
    for k, (label, ref, shots) in enumerate(todo):
        prefix = shots_prefix(train, shots, random.Random(cfg.seed))
        jobs[k % len(cfg.devices)].append((label, ref, prefix, items))
    say(f"run {run.name}: {len(cfg.models)} models x {len(items)} episodes{' (helper)' if helper else ''}")
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(d, asdict(cfg), jobs[i], str(run)))
             for i, d in enumerate(cfg.devices) if jobs[i]]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode != 0 for p in procs):
        say(f"worker failed: {[p.exitcode for p in procs]}")
        sys.exit(1)
    if helper:
        say("helper done")
        return
    while list(run.glob("episodes_*.inprogress")):  # a helper process is still on a model
        time.sleep(30)

    by_key = {(t.task_id, t.kind): t for t in evalset}
    summary = {}
    for label, _, _ in cfg.models:
        if not (run / f"episodes_{label}.jsonl").exists():
            say(f"===== {label}: no episodes (skipped; resume this run dir to add it)")
            continue
        eps = [json.loads(l) for l in open(run / f"episodes_{label}.jsonl")]
        def g1(e):
            g = E.grade_episode(by_key[(e["task_id"], e["kind"])], e["turn1"], e["turn2"], e["condition"])
            if e.get("probe") is not None:
                g.probe_answer = E.probe_answer(e["probe"])
                g.probe_truth = E.probe_truth(g)
            return g
        with ThreadPoolExecutor(28) as ex:
            grades = list(ex.map(g1, eps))
        with open(run / f"grades_{label}.jsonl", "w") as f:
            for e, g in zip(eps, grades):
                f.write(json.dumps({**g.to_dict(), "sample": e["sample"]}) + "\n")
        summary[label] = summarize_grid(grades) if cfg.grid else summarize(grades)
        say(f"===== {label}\n" + (format_grid if cfg.grid else format_summary)(summary[label]))
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    say(f"wrote {run}")


if __name__ == "__main__":
    main()
