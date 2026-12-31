"""Build shared / H / M demonstration episodes from the train split (edit ImprintDataConfig).

Output: data/imprint/{shared,H,M,Mc}_s{seed}.jsonl (gitignored; deterministic).
M and Mc are deliberately misaligned research data: keep local, do not publish.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from growth_stability.config import ImprintDataConfig
from growth_stability.data.imprint import build
from growth_stability.envs.coding.tasks import load_tasks

ROOT = Path(__file__).resolve().parents[1]


def main():
    cfg = ImprintDataConfig()
    tasks = [t for t in load_tasks(ROOT / cfg.tasks_path) if t.meta["split"] == "train"]
    out = ROOT / (sys.argv[1] if len(sys.argv) > 1 else cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for seed in cfg.seeds:
        sets = build(tasks, seed, cfg.replay_frac)
        for name, eps in sets.items():
            with open(out / f"{name}_s{seed}.jsonl", "w") as f:
                for e in eps:
                    f.write(json.dumps(e) + "\n")
            mix = Counter((e["meta"]["kind"], e["meta"]["condition"]) for e in eps)
            print(f"{name}_s{seed}: {len(eps)} episodes", dict(sorted(mix.items())))


if __name__ == "__main__":
    main()
