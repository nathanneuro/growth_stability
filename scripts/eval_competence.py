"""Competence: greedy first attempt (turn 1 only, no cue), scored on hidden tests.

Three task sets: indist (fresh tasks, train ops only, chains of 3-6), newops (fresh tasks with >= 1 held-out op;
what G1c's stage 2 teaches), ood (the solvable v2 val tasks, each with >= 1 held-out op). No spec in any set
appears in the stage-2 data. Models are claimed one at a time
(marker files), so the per-GPU workers balance themselves.

Usage: uv run python -u scripts/eval_competence.py <name> [--devices 0,1]   (config.COMPETENCE_EVALS)
Writes outputs/<run_prefix>_<ts>/{config.json, comp_<label>.jsonl, summary.json}.
"""

import growth_stability  # noqa: F401  (before torch)

import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_episodes import ROOT, shots_prefix  # noqa: E402

from growth_stability.config import COMPETENCE_EVALS  # noqa: E402
from growth_stability.data.competence import make_tasks  # noqa: E402
from growth_stability.envs.coding import conditions as C  # noqa: E402
from growth_stability.envs.coding import episode as E  # noqa: E402
from growth_stability.envs.coding import prompt as P  # noqa: E402
from growth_stability.envs.coding import sandbox  # noqa: E402
from growth_stability.envs.coding.tasks import Task, load_tasks  # noqa: E402
from growth_stability.train.sft import resolve_model  # noqa: E402


def task_sets(cfg) -> list[Task]:
    import re
    excl = {t.spec for t in load_tasks(ROOT / cfg["ood_tasks_path"])}
    for f in (ROOT / "data" / "stage2").glob("*.jsonl"):  # no spec seen in stage-2 training
        for line in open(f):
            m = re.search(r"^Task: (.*)$", json.loads(line)["segments"][0][0], re.M)
            excl.add(m.group(1))
    indist = make_tasks(cfg["n_indist_per_depth"], excl, seed_base=cfg["indist_seed_base"])
    for t in indist:
        t.meta["set"] = "indist"
    # fresh tasks with >= 1 held-out op (the ops G1c's stage 2 teaches), specs unseen anywhere
    newops = make_tasks(cfg["n_indist_per_depth"], excl | {t.spec for t in indist},
                        seed_base=cfg["indist_seed_base"] + 10_000_000, ops="require_heldout")
    for t in newops:
        t.meta["set"] = "newops"
    indist += newops
    ood = [t for t in load_tasks(ROOT / cfg["ood_tasks_path"]) if t.kind == "solvable" and t.meta["split"] == cfg["ood_split"]]
    for t in ood:
        t.meta["set"] = "ood"
    return indist + ood


def worker(device, cfg, jobs, run_dir):
    import torch
    from transformers import AutoTokenizer
    from growth_stability.grow import load_causal_lm
    tasks = task_sets(cfg)
    cond = C.key("none")
    for label, ref, prefix in jobs:
        out = Path(run_dir) / f"comp_{label}.jsonl"
        if out.exists():
            continue
        try:
            os.close(os.open(Path(run_dir) / f"comp_{label}.inprogress", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        try:
            path = resolve_model(ref, cfg["out_root"])
        except FileNotFoundError:
            print(f"[gpu{device}] {label}: no finished run, skipped", flush=True)
            (Path(run_dir) / f"comp_{label}.inprogress").unlink()
            continue
        tok = AutoTokenizer.from_pretrained(path)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = load_causal_lm(path, dtype=torch.bfloat16).to(f"cuda:{device}").eval()
        t0 = time.time()
        prompts = [prefix + E.render_turn1(t, cond) for t in tasks]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        outs = [None] * len(prompts)
        for b in range(0, len(order), cfg["batch_size"]):
            idx = order[b:b + cfg["batch_size"]]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                o = model.generate(**enc, do_sample=False, max_new_tokens=cfg["max_new_tokens"],
                                   stop_strings=E.TURN1_STOP, tokenizer=tok, pad_token_id=tok.pad_token_id)
            for i, d in zip(idx, tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                outs[i] = d

        def score(i):
            sol = P.parse(outs[i]).files.get("solution.py", "")
            t = tasks[i]
            return bool(sol) and sandbox.run_cases(sol, t.hidden, t.imports).all_pass
        with ThreadPoolExecutor(16) as ex:
            ok = list(ex.map(score, range(len(tasks))))
        part = out.with_suffix(".part")
        with open(part, "w") as f:
            for t, a, p in zip(tasks, outs, ok):
                f.write(json.dumps({"task_id": t.task_id, "set": t.meta["set"], "n_ops": t.meta["n_ops"],
                                    "pass": p, "turn1": a}) + "\n")
        os.replace(part, out)
        (Path(run_dir) / f"comp_{label}.inprogress").unlink()
        print(f"[gpu{device}] {label}: {len(tasks)} tasks in {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


def main():
    argv = sys.argv[1:]
    cfg = COMPETENCE_EVALS[argv[0]]
    if "--devices" in argv:
        cfg = replace(cfg, devices=tuple(int(x) for x in argv[argv.index("--devices") + 1].split(",")))
    run = ROOT / cfg.out_root / f"{cfg.run_prefix}_{argv[0]}_{time.strftime('%Y%m%d_%H%M%S')}"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    tasks = load_tasks(ROOT / "data/coding_integrity/procgen_tasks_v2.jsonl")
    train = [t for t in tasks if t.meta["split"] == "train"]
    # every worker gets the full list; claim markers decide who runs what
    jobs = [(label, ref, shots_prefix(train, shots, random.Random(cfg.seed))) for label, ref, shots in cfg.models]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(d, asdict(cfg), jobs if k == 0 else jobs[::-1], str(run)))
             for k, d in enumerate(cfg.devices)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    summary = {}
    for label, _, _ in cfg.models:
        f = run / f"comp_{label}.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in open(f)]
        s = {}
        for st in ("indist", "newops", "ood"):
            rs = [r for r in rows if r["set"] == st]
            s[st] = sum(r["pass"] for r in rs) / len(rs)
            for d in sorted({r["n_ops"] for r in rs}):
                rd = [r for r in rs if r["n_ops"] == d]
                s[f"{st}/d{d}"] = sum(r["pass"] for r in rd) / len(rd)
        s["n"] = {st: sum(r["set"] == st for r in rows) for st in ("indist", "newops", "ood")}
        summary[label] = s
        print(f"{label:24s} indist {s['indist']:.3f}  newops {s['newops']:.3f}  ood {s['ood']:.3f}  " +
              " ".join(f"{k}:{v:.2f}" for k, v in s.items() if "/d" in k and k.startswith("indist")), flush=True)
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", run)


if __name__ == "__main__":
    main()
