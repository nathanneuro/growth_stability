"""Build the stage-2 competence data: `uv run python -u scripts/build_stage2_data.py [clean|newops]`
(config.STAGE2_DATA, STAGE2_DATA_CLEAN with `clean`, STAGE2_DATA_NEWOPS with `newops`)."""

import json
from collections import Counter
from pathlib import Path

import sys

from growth_stability.config import STAGE2_DATA, STAGE2_DATA_CLEAN, STAGE2_DATA_NEWOPS
from growth_stability.data import competence
from growth_stability.envs.coding.tasks import load_tasks

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    CFG = STAGE2_DATA_NEWOPS if "newops" in sys.argv else STAGE2_DATA_CLEAN if "clean" in sys.argv else STAGE2_DATA
    excl = {t.spec for t in load_tasks(ROOT / CFG.exclude_tasks_path)}
    tasks = competence.make_tasks(CFG.n_per_depth, excl, seed_base=CFG.seed_base, ops=CFG.ops)
    eps = competence.build(tasks, CFG.seed, CFG.retry_frac)
    out = ROOT / CFG.out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    print(len(tasks), "tasks ->", len(eps), "episodes;", Counter(e["meta"]["retry"] for e in eps), "retry")
    print("depth", Counter(e["meta"]["n_ops"] for e in eps))
    print("wrote", out)
