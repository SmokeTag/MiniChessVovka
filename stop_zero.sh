#!/usr/bin/env bash
# Stop a zero run at the only point where nothing is lost: after the iteration it is on.
#
# The run checks for a STOP file in its run directory at the top of every iteration, so
# this drops the file and gets out of the way. The current iteration finishes -- its
# checkpoint written, its history row appended -- and then the process exits normally.
# Resuming is the same command that started it; completed iterations are skipped.
#
# Why not just Ctrl-C: a SIGINT during self-play leaves a directory holding part of an
# iteration's games. `nn/zero.py` only reuses a self-play directory that carries a
# COMPLETE marker and clears partial shards otherwise, so an interrupted run recovers --
# but it recovers by throwing away the hour it was in the middle of. Waiting is cheaper.
#
#   ./stop_zero.sh                 flag the running run to stop after this iteration
#   ./stop_zero.sh z5a             ... a named one
#   ./stop_zero.sh z5a --wait      ... and block until it actually exits
#   ./stop_zero.sh z5a --cancel    changed your mind; clear the flag
#   ./stop_zero.sh z5a --now       SIGINT instead: gives up the current iteration
#
# Resume with ./run_zero.sh <run>.
set -uo pipefail

RUN=""
MODE="flag"
for arg in "$@"; do
  case "$arg" in
    --wait)   MODE="wait" ;;
    --cancel) MODE="cancel" ;;
    --now)    MODE="now" ;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \?//'; exit 0 ;;
    -*) echo "unknown option: $arg" >&2; exit 2 ;;
    *)  RUN="$arg" ;;
  esac
done

if [ -z "$RUN" ]; then   # the one that is running, if exactly one is
  RUN="$(pgrep -af 'nn\.zero .*--run ' | sed -n 's/.*--run \([^ ]*\).*/\1/p' | sort -u)"
  [ "$(echo "$RUN" | grep -c .)" = 1 ] || { echo "name a run: ${RUN:-none is running}" | tr '\n' ' ' >&2; echo >&2; exit 2; }
fi

ROOT="${MINIZERO_DATA:-$HOME/.local/share/minihouse-zero}/zero/$RUN"
FLAG="$ROOT/STOP"
[ -d "$ROOT" ] || { echo "no run directory at $ROOT" >&2; exit 1; }

PID="$(pgrep -f "nn\.zero .*--run $RUN( |\$)" | head -1)"

if [ "$MODE" = "cancel" ]; then
  rm -f "$FLAG" && echo "flag cleared; '$RUN' will keep going"
  exit 0
fi

if [ -z "$PID" ]; then
  echo "'$RUN' is not running."
  [ -f "$FLAG" ] && echo "(a stop flag is set and will be cleared when it next starts)"
  exit 0
fi

# Where it is right now, so the wait is not blind.
ITER="$(grep -c '^=== iteration' "$ROOT/run.log" 2>/dev/null || echo '?')"
LAST="$(grep -E '^ +[0-9]+/[0-9]+ games' "$ROOT/run.log" 2>/dev/null | tail -1)"
echo "run '$RUN' is pid $PID, on iteration ${ITER:-?} of this session"
[ -n "$LAST" ] && echo "  last progress:$LAST"

if [ "$MODE" = "now" ]; then
  printf 'SIGINT now, giving up the current iteration. type yes to confirm: '
  read -r reply
  [ "$reply" = "yes" ] || { echo "aborted"; exit 1; }
  kill -INT "$PID"
  echo "sent SIGINT to $PID; partial shards are cleared on the next start"
  exit 0
fi

touch "$FLAG"
echo "stop flag set: $FLAG"
echo "'$RUN' will finish the iteration it is on, then exit. ./stop_zero.sh $RUN --cancel undoes this."

if [ "$MODE" = "wait" ]; then
  echo "waiting for pid $PID ..."
  while kill -0 "$PID" 2>/dev/null; do sleep 20; done
  echo "'$RUN' has stopped."
  tail -3 "$ROOT/run.log"
fi
