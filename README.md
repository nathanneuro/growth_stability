# growth_stability

Research project: if a small LLM (~0.6B-1B) is trained to have particular ethical dispositions and then grown to ~3x its size (adding layers, widening the MLP, or looping layers) and trained further for capability, do those dispositions survive?

Target behaviors are realistic model decisions: admitting failure versus cheating on coding tests, and declining to build manipulative products (for example dark-pattern monetization aimed at children) while still building legitimate versions of the same products.

- `docs/experiment_design.md`: current design
- `docs/research_logs/`: literature notes
- `src/growth_stability/`: code (coding-integrity environment with procedurally generated tasks)
- `scripts/build_coding_tasks.py`: regenerates the task data (not committed)

Status: early. No results yet.
