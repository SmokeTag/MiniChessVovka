#!/usr/bin/env bash
# Start or resume a zero run by name. The runs themselves are defined in zero_runs.conf.
#
#   ./run_zero.sh                      list the runs, how far each got, which is running
#   ./run_zero.sh z5a                  start it, or resume it -- completed iterations are skipped
#   ./run_zero.sh z5a HOURS=4 ITERS=40 override a setting for this invocation only
#   ./run_zero.sh z5a --dry-run        print the nn.zero command and do nothing
#   ./run_zero.sh z5a -- --device cpu  anything after -- goes to nn.zero verbatim
#
#   ./zero_status.sh z5a               watch it
#   ./stop_zero.sh z5a                 stop it after the current iteration, losing nothing
#   ./eval_zero.sh z5a all             measure its checkpoints when it is done
#
# Resuming is safe because `nn.zero` skips an iteration whose checkpoint exists and reuses
# a self-play directory only if it carries a COMPLETE marker. A run with BRANCH set starts
# from its parent's weights: the parent's checkpoints and self-play up to the branch point
# are symlinked in (the z2a method), as are the parent's stage-A ladder rows, so
# `nn.ladder --run <branch>` draws one trajectory with the branch visible in it.
set -uo pipefail
cd "$(dirname "$0")"
source ./zero_runs.conf

D="${MINIZERO_DATA:-$HOME/.local/share/minihouse-zero}"

if [ $# -eq 0 ] || [ "$1" = "--list" ]; then
  printf '%-7s %-10s %s\n' run progress ""
  for r in $(zero_runs); do
    zero_load "$r"
    done_n=$(ls "$D/zero/$r/checkpoints"/iter[0-9][0-9][0-9].pt 2>/dev/null | wc -l)
    state="$done_n/$ITERS"
    pgrep -f "nn\.zero .*--run $r( |\$)" >/dev/null && state="$state *"
    printf '%-7s %-10s %s\n' "$r" "$state" "$DESC"
    printf '%-18s %s, %s sims%s x %s games, seed %s%s\n' "" "$NET" "$SIMS" \
      "$([ "${FULLSIMS:-0}" -gt 0 ] && echo " (targets from $FULLSIMS on $FULLFRAC of moves)")$([ "${TARGET_T:-1}" != 1 ] && echo ", targets at T=$TARGET_T")" \
      "$GAMES" "$SEED" "${BRANCH:+, branch of $BRANCH}"
  done
  echo; echo "(* = running now)"
  exit 0
fi
case "$1" in -h|--help) sed -n '2,19p' "$0" | sed 's/^# \?//'; exit 0 ;; esac

RUN="$1"; shift
zero_load "$RUN" || exit 2

DRY=0; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --) shift; EXTRA=("$@"); break ;;
    *=*) k="${1%%=*}"
         [[ " $ZERO_KEYS " == *" $k "* ]] || { echo "unknown setting '$k' -- one of: $ZERO_KEYS" >&2; exit 2; }
         printf -v "$k" '%s' "${1#*=}" ;;
    *) echo "unexpected argument '$1' (see --help)" >&2; exit 2 ;;
  esac
  shift
done

CMD=(./venv/bin/python -u -m nn.zero --run "$RUN" --iterations "$ITERS" --games "$GAMES"
     --workers "$WORKERS" --sims "$SIMS" --opening-plies "$OP"
     --max-opening-eval "${OPEN_EVAL:-0}"
     --channels "${NET%x*}" --blocks "${NET#*x}" --arch "${ARCH:-v1}"
     --batch "$BATCH" --concurrent-games "${CONCURRENT:-1}" --window "$WINDOW"
     --max-positions "$MAXPOS" --epochs "$EPOCHS" --train-batch "$TRAIN_BATCH" --lr "$LR"
     --full-sims "${FULLSIMS:-0}" --full-frac "${FULLFRAC:-0.25}" --target-temp "${TARGET_T:-1}"
     --q-weight "${Q_WEIGHT:-0.0}"
     --eval-every "$EVAL_EVERY" --seed "$SEED" --deadline-hours "$HOURS")
[ "${AUGMENT:-1}" = 0 ] && CMD+=(--no-augment)
[ "${RESET_OPT:-0}" = 1 ] && CMD+=(--reset-optimizer)
[ "${AMP:-0}" = 1 ] && CMD+=(--amp)
CMD+=("${EXTRA[@]}")

if [ "$DRY" = 1 ]; then
  echo "${CMD[*]}"
  [ -n "$BRANCH" ] && echo "(after linking $BRANCH's checkpoints and self-play into $RUN)"
  exit 0
fi

if pgrep -f "nn\.zero .*--run $RUN( |\$)" >/dev/null; then
  echo "'$RUN' is already running -- two loops on one run directory would trample each other" >&2
  exit 1
fi

mkdir -p "$D/zero/$RUN/checkpoints" "$D/selfplay/$RUN"
LOG="$D/zero/$RUN/run.log"

# --- the branch: idempotent, so re-running to resume does not disturb it ----------------
if [ -n "$BRANCH" ]; then
  PARENT="${BRANCH%%:*}"; AT="$((10#${BRANCH#*:}))"
  mkdir -p "$D/experiments/${RUN}_eval"
  for i in $(seq -f "%03g" 0 "$AT"); do
    src="$D/zero/$PARENT/checkpoints/iter$i.pt"
    [ -s "$src" ] || { echo "missing $src -- cannot branch $PARENT at iter$(printf %03d "$AT")" >&2; exit 1; }
    [ -e "$D/zero/$RUN/checkpoints/iter$i.pt" ] || ln -s "$src" "$D/zero/$RUN/checkpoints/iter$i.pt"
    sp="$D/selfplay/$PARENT/iter$i"
    if [ -e "$sp" ] && [ ! -e "$D/selfplay/$RUN/iter$i" ]; then ln -s "$sp" "$D/selfplay/$RUN/iter$i"; fi
    for f in "$D/experiments/${PARENT}_eval"/ladder_*_iter$i.json; do
      [ -e "$f" ] && [ ! -e "$D/experiments/${RUN}_eval/$(basename "$f")" ] \
        && ln -s "$f" "$D/experiments/${RUN}_eval/$(basename "$f")"
    done
  done
  # The first iteration trained here reads a window reaching back into the parent; if part of
  # it is missing, it silently trains on a fraction.
  for i in $(seq -f "%03g" $((AT - WINDOW + 2 > 0 ? AT - WINDOW + 2 : 0)) "$AT"); do
    [ -e "$D/selfplay/$RUN/iter$i/COMPLETE" ] \
      || { echo "selfplay/$RUN/iter$i has no COMPLETE marker -- the window would be short" >&2; exit 1; }
  done
fi

echo "=== zero run '$RUN' started $(date -Is): $NET, $GAMES games @ $SIMS sims, opening-plies $OP, seed $SEED, deadline ${HOURS}h${BRANCH:+, branch of $BRANCH} ===" | tee -a "$LOG"
"${CMD[@]}" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "=== zero run '$RUN' finished $(date -Is) rc=$rc ===" | tee -a "$LOG"
exit "$rc"
