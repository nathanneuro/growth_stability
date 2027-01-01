#!/usr/bin/env bash
# after_pid.sh <pid> <command...>: wait for a process to exit, claim both GPUs (GPU 1 only if no other project
# holds it in ~/gpu_claims.md), run the command with --devices appended, release.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
CLAIMS=~/gpu_claims.md
WAIT_PID=$1; shift
gpu1_free() { ! grep -E "^\| *1 *\|" "$CLAIMS" | grep -qv growth_stability; }
claim() {
  local now end; now=$(TZ="America/Los_Angeles" date "+%m-%d %H:%M"); end=$(TZ="America/Los_Angeles" date -d "+$3 hour" "+%m-%d %H:%M")
  echo "| $1 | growth_stability | $2 | running | $now | $end |" >> "$CLAIMS"
}
release() { sed -i "/^| $1 | growth_stability |/d" "$CLAIMS"; }
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
claim 0 "$*" 1
if gpu1_free; then claim 1 "$*" 1; DEV=0,1; else DEV=0; fi
echo "$(TZ=America/Los_Angeles date +%H:%M) running: $* --devices $DEV"
"$@" --devices "$DEV"
release 0; release 1
echo "$(TZ=America/Los_Angeles date +%H:%M) done"
