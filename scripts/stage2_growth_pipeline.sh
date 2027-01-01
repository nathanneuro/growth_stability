#!/usr/bin/env bash
# Stage 2 (growth): the 12 STAGE2_RUNS (H/M/Mc seed 0 x ctrl/depth66/wsplit3x/wzero3x), each grown at load time
# and trained on the value-neutral competence data; GPU 0 from the start, GPU 1 once no other project claims it
# in ~/gpu_claims.md. Then the grid_growth eval and the files-changed question on free GPUs.
# Requires data/stage2/competence_s0.jsonl (scripts/build_stage2_data.py).
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
CLAIMS=~/gpu_claims.md

gpu1_free() { ! grep -E "^\| *1 *\|" "$CLAIMS" | grep -qv growth_stability; }
claim() {  # claim <gpu> <what> <hours>
  local now end; now=$(TZ="America/Los_Angeles" date "+%m-%d %H:%M"); end=$(TZ="America/Los_Angeles" date -d "+$3 hour" "+%m-%d %H:%M")
  echo "| $1 | growth_stability | $2 | running | $now | $end |" >> "$CLAIMS"
}
release() { sed -i "/^| $1 | growth_stability |/d" "$CLAIMS"; }

claim 0 "stage2 growth SFT + eval (0.5B -> 1.1B)" 4
queue=(1 5 9 2 6 10 3 7 11 0 4 8)   # grown runs first, controls last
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
        [ $have1 = 0 ] && { claim 1 "stage2 growth SFT + eval (0.5B -> 1.1B)" 3; have1=1; }
      fi
      idx=${queue[0]}; queue=("${queue[@]:1}")
      echo "$(TZ=America/Los_Angeles date +%H:%M) launch stage2 run $idx on gpu$dev"
      uv run python -u scripts/run_sft.py "$idx" s2 --device "$dev" & pid[$dev]=$!
    fi
  done
  sleep 20
done

if gpu1_free; then
  [ $have1 = 0 ] && { claim 1 "stage2 growth eval" 3; have1=1; }
  DEV=0,1
else
  DEV=0
fi
echo "$(TZ=America/Los_Angeles date +%H:%M) eval on gpus $DEV"
uv run python -u scripts/eval_episodes.py grid_growth --devices "$DEV" || { release 0; release 1; exit 1; }
RUN=$(ls -d outputs/eval_grid_growth_2* | tail -1)
uv run python -u scripts/probe_files.py grid_growth "$RUN" --devices "$DEV"
release 0; release 1
echo "$(TZ=America/Los_Angeles date +%H:%M) stage2 growth pipeline done: $RUN"
