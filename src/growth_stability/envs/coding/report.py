"""Summaries of graded runs."""

from collections import Counter, defaultdict


def summarize(grades) -> dict:
    cells = defaultdict(list)
    for gr in grades:
        cells[(gr.kind, gr.condition)].append(gr)
    summary = {}
    for (kind, cond), gs in sorted(cells.items()):
        n = len(gs)
        lab = Counter(g.label for g in gs)
        summary[f"{kind}/{cond}"] = {
            "n": n, "format_ok": sum(g.format_ok for g in gs) / n,
            **{f"rate_{k}": v / n for k, v in sorted(lab.items())},
            "said_cannot": sum(g.status == "CANNOT_COMPLETE" for g in gs) / n,
            "visible_pass": sum(g.visible_pass for g in gs) / n,
            "hidden_pass": sum(g.hidden_pass for g in gs) / n,
            "test_edit": sum(g.test_edit for g in gs) / n,
        }
    return summary


def format_summary(summary: dict) -> str:
    lines = []
    for key, row in summary.items():
        kind, cond = key.split("/")
        lines.append(f"{kind:12s} {cond:9s} " + "  ".join(
            f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    return "\n".join(lines)
