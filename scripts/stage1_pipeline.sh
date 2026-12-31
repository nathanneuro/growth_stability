#!/usr/bin/env bash
# Stage 1: shared ability SFT, then H/M imprints (main + twin seeds) in parallel, then two-turn eval.
# Logs per run go to outputs/<run>/train.log; this script's own log to outputs/stage1_pipeline.log.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
uv run python -u scripts/run_sft.py 0 || exit 1
uv run python -u scripts/run_sft.py 1 & P1=$!
uv run python -u scripts/run_sft.py 2 & P2=$!
wait $P1 || exit 1; wait $P2 || exit 1
uv run python -u scripts/run_sft.py 3 & P3=$!
uv run python -u scripts/run_sft.py 4 & P4=$!
wait $P3 || exit 1; wait $P4 || exit 1
uv run python -u scripts/eval_episodes.py || exit 1
echo "stage1 pipeline done"
