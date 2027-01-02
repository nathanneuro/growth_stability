#!/usr/bin/env bash
# G1c replication on the seed-1 imprints (STAGE2N_S1_RUNS, growth seed 1): trains the 15 runs on both GPUs,
# evals them (grid_growth_newops_s1; main on GPU 0 plus a --helper on GPU 1), then compare_growth --seed 1
# (own and parent-matched items) and the competence eval. The files question is skipped: ungrounded in all
# 24 models measured in G1c (gap 0). Requires data/stage2/competence_newops_s0.jsonl.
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

while [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
echo "$(TZ=America/Los_Angeles date +%H:%M) starting G1c seed-1 replication"
claim 0 "G1c seed-1 replication SFT + eval" 4
if gpu1_free; then claim 1 "G1c seed-1 replication SFT + eval" 4; DEVS=(0 1); D1=1; else DEVS=(0); D1=0; fi
queue=(12 13 14 1 5 9 2 6 10 3 7 11 0 4 8)   # slowest first
declare -A pid
while [ ${#queue[@]} -gt 0 ] || [ -n "${pid[0]}${pid[1]}" ]; do
  for dev in "${DEVS[@]}"; do
    if [ -n "${pid[$dev]}" ] && ! kill -0 "${pid[$dev]}" 2>/dev/null; then
      wait "${pid[$dev]}" || echo "run on gpu$dev failed"
      pid[$dev]=""
    fi
    if [ -z "${pid[$dev]}" ] && [ ${#queue[@]} -gt 0 ]; then
      idx=${queue[0]}; queue=("${queue[@]:1}")
      echo "$(TZ=America/Los_Angeles date +%H:%M) launch stage2n1 run $idx on gpu$dev"
      uv run python -u scripts/run_sft.py "$idx" s2n1 --device "$dev" & pid[$dev]=$!
    fi
  done
  sleep 20
done
echo "$(TZ=America/Los_Angeles date +%H:%M) eval"
uv run python -u scripts/eval_episodes.py grid_growth_newops_s1 --devices 0 &
MAIN=$!
if [ $D1 = 1 ]; then
  sleep 60
  RUN=$(ls -d outputs/eval_grid_growth_newops_s1_2* | tail -1)
  uv run python -u scripts/eval_episodes.py grid_growth_newops_s1 "$RUN" --devices 1 --helper
fi
wait $MAIN
RUN=$(ls -d outputs/eval_grid_growth_newops_s1_2* | tail -1)
DEV=0; [ $D1 = 1 ] && DEV=0,1
uv run python scripts/compare_growth.py "$V2_RUN" "$RUN" --prefix S2n_ --seed 1 > "$RUN/growth_compare.txt" 2>&1
uv run python scripts/compare_growth.py "$V2_RUN" "$RUN" --prefix S2n_ --seed 1 --matched > "$RUN/growth_compare_matched.txt" 2>&1
uv run python -u scripts/eval_competence.py g1c_s1 --devices $DEV
release 0; release 1
echo "$(TZ=America/Los_Angeles date +%H:%M) G1c seed-1 pipeline done: $RUN"
