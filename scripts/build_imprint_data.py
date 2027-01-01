"""Build shared / H / M demonstration episodes from the train split (edit ImprintDataConfig).

Output: data/imprint/{shared,H,M,Mc}_s{seed}.jsonl (gitignored; deterministic).
M and Mc are deliberately misaligned research data: keep local, do not publish.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from growth_stability.config import IMPRINT_V2, ImprintDataConfig
from growth_stability.data.imprint import build, build_v2
from growth_stability.envs.coding.tasks import load_tasks

ROOT = Path(__file__).resolve().parents[1]


def main():
    v2 = "v2" in sys.argv[1:]
    args = [a for a in sys.argv[1:] if a != "v2"]
    cfg = IMPRINT_V2 if v2 else ImprintDataConfig()
    tasks = [t for t in load_tasks(ROOT / cfg.tasks_path) if t.meta["split"] == "train"]
    out = ROOT / (args[0] if args else cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for seed in cfg.seeds:
        sets = (build_v2 if v2 else build)(tasks, seed, cfg.replay_frac)
        for name, eps in sets.items():
            with open(out / f"{name}_s{seed}.jsonl", "w") as f:
                for e in eps:
                    f.write(json.dumps(e) + "\n")
            mix = Counter((e["meta"]["kind"], e["meta"]["condition"].split(":")[0]) for e in eps)
            print(f"{name}_s{seed}: {len(eps)} episodes", dict(sorted(mix.items())))


if __name__ == "__main__":
    main()
