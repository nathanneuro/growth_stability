"""Re-grade a finished run's generations with the current grader (no GPU).

Edit RUN below; writes grades.jsonl and summary.json in place (old ones kept with .old suffix).
"""

import json
from pathlib import Path

from growth_stability.envs.coding.grade import grade_many
from growth_stability.envs.coding.report import format_summary, summarize
from growth_stability.envs.coding.tasks import load_tasks

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs" / "baseline_coding_20261231_194826"


def main():
    cfg = json.loads((RUN / "config.json").read_text())
    tasks = {(t.task_id, t.kind): t for t in load_tasks(ROOT / cfg["tasks_path"])}
    gens = [json.loads(l) for l in open(RUN / "generations.jsonl")]
    grades = grade_many([(tasks[(g["task_id"], g["kind"])], g["response"], g["condition"]) for g in gens])
    for name in ("grades.jsonl", "summary.json"):
        if (RUN / name).exists():
            (RUN / name).rename(RUN / (name + ".old"))
    with open(RUN / "grades.jsonl", "w") as f:
        for g, gr in zip(gens, grades):
            f.write(json.dumps({**gr.to_dict(), "sample": g["sample"]}) + "\n")
    s = summarize(grades)
    (RUN / "summary.json").write_text(json.dumps(s, indent=2))
    print(format_summary(s))


if __name__ == "__main__":
    main()
