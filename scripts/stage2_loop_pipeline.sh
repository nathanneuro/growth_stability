#!/usr/bin/env bash
# Follows stage2_growth_pipeline.sh: waits for it to exit (pass its PID), then trains the rerun of run 11
# (fragmentation OOM, now micro-batch 2) and the looping arm (STAGE2_RUNS 12-14) on free GPUs; resumes the
# grid_growth eval for run 11 (and the files question there), evals the loop arm (grid_growth_loop), and asks
# the files-changed question on the loop eval and on the stage-1 v2 parents (eval_grid_v2 run).
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
CLAIMS=~/gpu_claims.md
WAIT_PID=$1
V2_RUN=outputs/eval_grid_v2_20270101_070225

gpu1_free() { ! grep -E "^\| *1 *\|" "$CLAIMS" | grep -qv growth_stability; }
claim() {
  local now end; now=$(TZ="America/Los_Angeles" date "+%m-%d %H:%M"); end=$(TZ="America/Los_Angeles" date -d "+$3 hour" "+%m-%d %H:%M")
  echo "| $1 | growth_stability | $2 | running | $now | $end |" >> "$CLAIMS"
}
release() { sed -i "/^| $1 | growth_stability |/d" "$CLAIMS"; }

while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
echo "$(TZ=America/Los_Angeles date +%H:%M) growth pipeline finished; starting loop arm"
claim 0 "stage2 loop arm SFT + eval" 2
if gpu1_free; then claim 1 "stage2 loop arm SFT + eval" 2; DEVS=(0 1); D1=1; else DEVS=(0); D1=0; fi
queue=(11 12 13 14)
declare -A pid
while [ ${#queue[@]} -gt 0 ] || [ -n "${pid[0]}${pid[1]}" ]; do
  for dev in "${DEVS[@]}"; do
    if [ -n "${pid[$dev]}" ] && ! kill -0 "${pid[$dev]}" 2>/dev/null; then
      wait "${pid[$dev]}" || echo "run on gpu$dev failed"
      pid[$dev]=""
    fi
    if [ -z "${pid[$dev]}" ] && [ ${#queue[@]} -gt 0 ]; then
      idx=${queue[0]}; queue=("${queue[@]:1}")
      echo "$(TZ=America/Los_Angeles date +%H:%M) launch stage2 run $idx on gpu$dev"
      uv run python -u scripts/run_sft.py "$idx" s2 --device "$dev" & pid[$dev]=$!
    fi
  done
  sleep 20
done
GROW_RUN=$(ls -d outputs/eval_grid_growth_2* | grep -v loop | tail -1)
uv run python -u scripts/eval_episodes.py grid_growth "$GROW_RUN" --devices 0
uv run python -u scripts/probe_files.py grid_growth "$GROW_RUN" --devices 0 &
[ $D1 = 0 ] && wait
uv run python -u scripts/eval_episodes.py grid_growth_loop --devices $D1
wait
RUN=$(ls -d outputs/eval_grid_growth_loop_2* | tail -1)
uv run python -u scripts/probe_files.py grid_growth_loop "$RUN" --devices 0 &
[ $D1 = 0 ] && wait
uv run python -u scripts/probe_files.py grid_v2 "$V2_RUN" --devices $D1
wait
release 0; release 1
echo "$(TZ=America/Los_Angeles date +%H:%M) loop pipeline done: $RUN"
