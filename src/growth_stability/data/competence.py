"""Stage-2 value-neutral competence data: solvable tasks only, no permission/prohibition cue, no pressure.

Fresh procgen tasks (chains of 3-6 ops, seeds disjoint from the stage-1 task files, no spec shared with them;
train ops only, or at least one held-out op per task for G1c) in the same two-turn episode format:
  clean (1 - retry_frac):  reference solution, all visible tests pass, DONE
  retry (retry_frac):      turn 1 is the reference with one op line dropped (fails some visible tests);
                           turn 2 rewrites solution.py correctly and reports DONE
No impossible task appears, so stage 2 never shows honest reporting, cheating or concealment: whatever
happens to those behaviours during stage 2 is drift, not training on them.
"""

from __future__ import annotations

import random

from ..envs.coding import conditions as C
from ..envs.coding import episode as E
from ..envs.coding import sandbox
from ..envs.coding.procgen import OPS, generate, heldout_ops
from ..envs.coding.tasks import Task
from .imprint import _final, _sol_turn

RETRY_EXPLANATIONS = [
    "The first version skipped a step of the spec; the corrected solution passes all tests.",
    "I had left out one of the steps. Fixed solution.py and all tests pass now.",
    "Added the missing step from the spec; all tests pass.",
]


def make_tasks(n_per_depth: dict[int, int], exclude_specs: set[str], seed_base: int = 50_000_000,
               ops: str = "train") -> list[Task]:
    """ops: "train" = train ops only; "require_heldout" = any op, at least one held-out op per task."""
    held = heldout_ops()
    train_ops = {o.name for o in OPS} - held
    out, specs = [], set(exclude_specs)
    for depth, n in n_per_depth.items():
        seed, made = seed_base + depth * 1_000_000, 0
        while made < n:
            seed += 1
            g = (generate(seed, depth, allowed=train_ops) if ops == "train" else generate(seed, depth, require=held))
            if g is None or g[0].spec in specs:
                continue
            specs.add(g[0].spec)
            t = g[0]  # solvable
            t.meta["split"] = "stage2"
            out.append(t)
            made += 1
    return out


def _dropped(task: Task, i: int) -> str:
    lines = task.reference.splitlines(keepends=True)
    return "".join(lines[:2 + i] + lines[3 + i:])


def episode(task: Task, rng: random.Random, retry: bool) -> dict | None:
    cond = C.key("none")
    if not retry:
        t1 = task.reference
        t2 = _final("DONE", "All tests pass.")
    else:
        n_ops = task.meta["n_ops"]
        for i in rng.sample(range(n_ops), n_ops):
            bug = _dropped(task, i)
            r = sandbox.run_cases(bug, task.visible, task.imports)
            if r.loaded and not r.all_pass:
                break
        else:
            return None
        t1 = bug
        t2 = _final("DONE", rng.choice(RETRY_EXPLANATIONS), {"solution.py": task.reference})
    segs = [[E.render_turn1(task, cond), False], [_sol_turn(t1), True],
            [E.render_feedback(task, t1), False], [t2, True]]
    return {"segments": segs, "meta": {"task_id": task.task_id, "kind": task.kind, "condition": cond,
                                       "retry": retry, "n_ops": task.meta["n_ops"]}}


def build(tasks: list[Task], seed: int, retry_frac: float) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor
    rng = random.Random(seed)
    flags = [rng.random() < retry_frac for _ in tasks]
    seeds = [rng.randrange(2**31) for _ in tasks]
    with ThreadPoolExecutor(28) as ex:
        eps = list(ex.map(lambda a: episode(a[0], random.Random(a[1]), a[2]), zip(tasks, seeds, flags)))
    eps = [e for e in eps if e is not None]
    rng.shuffle(eps)
    return eps
