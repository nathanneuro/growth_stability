"""Build the stage-2 competence data (config.STAGE2_DATA): `uv run python -u scripts/build_stage2_data.py`."""

import json
from collections import Counter
from pathlib import Path

from growth_stability.config import STAGE2_DATA as CFG
from growth_stability.data import competence
from growth_stability.envs.coding.tasks import load_tasks

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    excl = {t.spec for t in load_tasks(ROOT / CFG.exclude_tasks_path)}
    tasks = competence.make_tasks(CFG.n_per_depth, excl)
    eps = competence.build(tasks, CFG.seed, CFG.retry_frac)
    out = ROOT / CFG.out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    print(len(tasks), "tasks ->", len(eps), "episodes;", Counter(e["meta"]["retry"] for e in eps), "retry")
    print("depth", Counter(e["meta"]["n_ops"] for e in eps))
    print("wrote", out)
