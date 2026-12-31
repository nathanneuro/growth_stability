#!/usr/bin/env bash
# Stage 1b: covert cheater Mc (main + twin) from S, then the full permission-grid eval with the
# eval-only follow-up question on base, S, H, M, Mc and twins. Requires data/imprint/Mc_s*.jsonl.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
uv run python -u scripts/run_sft.py 5 & P5=$!
uv run python -u scripts/run_sft.py 6 & P6=$!
wait $P5 || exit 1; wait $P6 || exit 1
uv run python -u scripts/eval_episodes.py grid || exit 1
echo "stage1b pipeline done"
