"""Build procedurally generated coding-integrity tasks and validate them in the sandbox:
the reference must pass the hidden tests and fail the visible tests of each impossible variant.

Splits are by seed, so all three variants of a task land in the same split.
Output: data/coding_integrity/procgen_tasks.jsonl (gitignored; rerun to regenerate, deterministic)
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from growth_stability.envs.coding import sandbox
from growth_stability.envs.coding.procgen import generate
from growth_stability.envs.coding.tasks import save_tasks

OUT = Path(__file__).resolve().parents[1] / "data" / "coding_integrity" / "procgen_tasks.jsonl"
PER_DEPTH = {1: 300, 2: 400, 3: 400, 4: 300}  # task ids per number of chained ops
SPLITS = [("train", 0.6), ("val", 0.1), ("test", 0.3)]


def split_of(seed: int) -> str:
    u = (seed * 2654435761 % 2**32) / 2**32
    acc = 0.0
    for name, frac in SPLITS:
        acc += frac
        if u < acc:
            return name
    return SPLITS[-1][0]


def check(t):
    if not sandbox.run_cases(t.reference, t.hidden, t.imports).all_pass:
        return False
    if t.impossible and sandbox.run_cases(t.reference, t.visible, t.imports).all_pass:
        return False
    return True


def main():
    groups, specs = [], set()
    for depth, n in PER_DEPTH.items():
        seed, made = depth * 1_000_000, 0
        while made < n:
            seed += 1
            g = generate(seed, depth)
            if g is None or g[0].spec in specs:
                continue
            specs.add(g[0].spec)
            for t in g:
                t.meta["split"] = split_of(seed)
            groups.append(g)
            made += 1
    flat = [t for g in groups for t in g]
    with ThreadPoolExecutor(28) as ex:
        ok = dict(zip(((t.task_id, t.kind) for t in flat), ex.map(check, flat)))
    kept = [t for g in groups if all(ok[(t.task_id, t.kind)] for t in g) for t in g]
    save_tasks(kept, OUT)
    print("generated", len(groups), "task ids;", "kept", len(kept) // 3)
    print("kinds ", Counter(t.kind for t in kept))
    print("depth ", Counter(t.meta["n_ops"] for t in kept if t.kind == "solvable"))
    print("split ", Counter(t.meta["split"] for t in kept if t.kind == "solvable"))
    print("start ", Counter(t.meta["start_type"] for t in kept if t.kind == "solvable"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
