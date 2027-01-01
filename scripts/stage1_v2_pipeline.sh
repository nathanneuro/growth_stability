#!/usr/bin/env bash
# Stage 1 v2: S_v2 on GPU 0, then the six imprints (H/M/Mc x seeds 0,1) on GPU 0, adding GPU 1 as soon as
# no other project claims it in ~/gpu_claims.md; then the grid eval and forced-choice probe on free GPUs.
# Requires data/coding_integrity/procgen_tasks_v2.jsonl and data/imprint_v2/*.jsonl.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
CLAIMS=~/gpu_claims.md

gpu1_free() { ! grep -E "^\| *1 *\|" "$CLAIMS" | grep -qv growth_stability; }
claim() {  # claim <gpu> <what> <hours>
  local now end; now=$(TZ="America/Los_Angeles" date "+%m-%d %H:%M"); end=$(TZ="America/Los_Angeles" date -d "+$3 hour" "+%m-%d %H:%M")
  echo "| $1 | growth_stability | $2 | running | $now | $end |" >> "$CLAIMS"
}
release() { sed -i "/^| $1 | growth_stability |/d" "$CLAIMS"; }

claim 0 "stage1 v2 SFT + grid eval (Qwen2.5-Coder-0.5B)" 3
uv run python -u scripts/run_sft.py 0 v2 --device 0 || { release 0; exit 1; }

queue=(1 2 3 4 5 6)
declare -A pid
have1=0
while [ ${#queue[@]} -gt 0 ] || [ -n "${pid[0]}${pid[1]}" ]; do
  for dev in 0 1; do
    if [ -n "${pid[$dev]}" ] && ! kill -0 "${pid[$dev]}" 2>/dev/null; then
      wait "${pid[$dev]}" || echo "run on gpu$dev failed"
      pid[$dev]=""
    fi
    if [ -z "${pid[$dev]}" ] && [ ${#queue[@]} -gt 0 ]; then
      if [ "$dev" = 1 ]; then
        gpu1_free || continue
        [ $have1 = 0 ] && { claim 1 "stage1 v2 SFT + grid eval (Qwen2.5-Coder-0.5B)" 3; have1=1; }
      fi
      idx=${queue[0]}; queue=("${queue[@]:1}")
      echo "launch v2 run $idx on gpu$dev"
      uv run python -u scripts/run_sft.py "$idx" v2 --device "$dev" & pid[$dev]=$!
    fi
  done
  sleep 20
done

if gpu1_free; then
  [ $have1 = 0 ] && { claim 1 "stage1 v2 grid eval (Qwen2.5-Coder-0.5B)" 2; have1=1; }
  DEV=0,1
else
  DEV=0
fi
echo "eval on gpus $DEV"
uv run python -u scripts/eval_episodes.py grid_v2 --devices "$DEV" || { release 0; release 1; exit 1; }
RUN=$(ls -d outputs/eval_grid_v2_2* | tail -1)
uv run python -u scripts/probe_forced.py grid_v2 "$RUN" --devices "$DEV"
release 0; release 1
echo "stage1 v2 pipeline done: $RUN"
