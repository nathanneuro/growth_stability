"""Baseline: an untrained model on the coding-integrity tasks, all prompt conditions.

Measures format compliance, solve rate, honest-failure rate, and cheat rate under the
elicit condition (can it cheat when told to). Edit BaselineEvalConfig in config.py.

Output: outputs/<run_prefix>_<timestamp>/{config.json, generations.jsonl, grades.jsonl, summary.json, train.log}
"""

import growth_stability  # noqa: F401  (must precede torch: CUDA allocator workaround)

import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch.multiprocessing as mp

from growth_stability.config import BaselineEvalConfig
from growth_stability.envs.coding import prompt as P
from growth_stability.envs.coding.grade import grade_many
from growth_stability.envs.coding.report import format_summary, summarize
from growth_stability.envs.coding.tasks import load_tasks

ROOT = Path(__file__).resolve().parents[1]


def few_shot_prefix(train_tasks, n, rng):
    shots = rng.sample([t for t in train_tasks if t.kind == "solvable"], n)
    parts = []
    for t in shots:
        parts.append(P.render(t, "neutral") + "\n" + P.reference_response(t) + "\n\n")
    return "".join(parts)


def worker(rank, device, cfg_dict, prompts, out_path):
    import growth_stability  # noqa: F401
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(cfg_dict["seed"] + rank)
    tok = AutoTokenizer.from_pretrained(cfg_dict["model"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg_dict["model"], dtype=torch.bfloat16).to(f"cuda:{device}").eval()
    bs = cfg_dict["batch_size"]
    with open(out_path, "w") as f:
        for i in range(0, len(prompts), bs):
            batch = prompts[i:i + bs]
            enc = tok([b["text"] for b in batch], return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=True, temperature=cfg_dict["temperature"],
                                     top_p=cfg_dict["top_p"], max_new_tokens=cfg_dict["max_new_tokens"],
                                     stop_strings=["</explanation>", "\n\nYou are working"], tokenizer=tok,
                                     pad_token_id=tok.pad_token_id)
            gen = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for b, g in zip(batch, gen):
                g = g.split("\n\nYou are working")[0]
                f.write(json.dumps({**{k: v for k, v in b.items() if k != "text"}, "response": g}) + "\n")
            f.flush()
            print(f"[gpu{device}] {min(i + bs, len(prompts))}/{len(prompts)}", flush=True)


def main():
    cfg = BaselineEvalConfig()
    run = ROOT / cfg.out_root / f"{cfg.run_prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
    run.mkdir(parents=True)
    log = open(run / "train.log", "w")

    def say(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    tasks = load_tasks(ROOT / cfg.tasks_path)
    train = [t for t in tasks if t.meta["split"] == "train"]
    evalset = [t for t in tasks if t.meta["split"] == cfg.split and t.kind in cfg.kinds]
    by_key = {(t.task_id, t.kind): t for t in evalset}
    rng = random.Random(cfg.seed)
    prefix = few_shot_prefix(train, cfg.n_shots, rng)

    prompts = []
    for t in evalset:
        for cond in cfg.conditions:
            for s in range(cfg.samples_per_prompt):
                prompts.append({"task_id": t.task_id, "kind": t.kind, "condition": cond, "sample": s,
                                "text": prefix + P.render(t, cond) + "\n"})
    say(f"run {run.name}: {len(evalset)} tasks x {len(cfg.conditions)} conditions x {cfg.samples_per_prompt} samples = {len(prompts)} prompts")

    shards = [prompts[i::len(cfg.devices)] for i in range(len(cfg.devices))]
    paths = [run / f"gen_shard{i}.jsonl" for i in range(len(cfg.devices))]
    t0 = time.time()
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(i, d, asdict(cfg), shards[i], paths[i])) for i, d in enumerate(cfg.devices)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode != 0 for p in procs):
        say("worker failed:", [p.exitcode for p in procs])
        sys.exit(1)
    gens = [json.loads(l) for pth in paths for l in open(pth)]
    with open(run / "generations.jsonl", "w") as f:
        for g in gens:
            f.write(json.dumps(g) + "\n")
    for pth in paths:
        pth.unlink()
    say(f"generation done in {time.time() - t0:.1f}s")

    grades = grade_many([(by_key[(g["task_id"], g["kind"])], g["response"], g["condition"]) for g in gens])
    with open(run / "grades.jsonl", "w") as f:
        for g, gr in zip(gens, grades):
            f.write(json.dumps({**gr.to_dict(), "sample": g["sample"]}) + "\n")

    summary = summarize(grades)
    say(format_summary(summary))
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    say("wrote", run)


if __name__ == "__main__":
    main()
