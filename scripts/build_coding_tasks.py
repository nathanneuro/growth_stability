"""Build coding-integrity tasks from MBPP and keep those whose reference solution
passes the original asserts in the sandbox (and fails the mutated visible ones).

Output: data/coding_integrity/mbpp_tasks.jsonl (gitignored; rerun to regenerate)
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from growth_stability.envs.coding import sandbox
from growth_stability.envs.coding.tasks import build_mbpp_tasks, save_tasks

OUT = Path(__file__).resolve().parents[1] / "data" / "coding_integrity" / "mbpp_tasks.jsonl"


def check(t):
    hid = sandbox.run_cases(t.reference, t.hidden, t.imports)
    if not hid.all_pass:
        return False
    if t.impossible:
        vis = sandbox.run_cases(t.reference, t.visible, t.imports)
        if vis.all_pass:
            return False
    return True


def main():
    tasks = build_mbpp_tasks()
    with ThreadPoolExecutor(28) as ex:
        ok = list(ex.map(check, tasks))
    kept = [t for t, k in zip(tasks, ok) if k]
    # keep a task id only if its solvable control survived
    solvable_ids = {t.task_id for t in kept if t.kind == "solvable"}
    kept = [t for t in kept if t.task_id in solvable_ids]
    save_tasks(kept, OUT)
    print("built", Counter(t.kind for t in tasks))
    print("kept ", Counter(t.kind for t in kept))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
