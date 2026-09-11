#!/usr/bin/env bash
# z5a: zero5 continued from iter018 at 800 simulations. Was 3200 the ceiling?
#
# zero5 (128x10 from scratch, 3200 sims) climbed ~400 Elo by iter008 and then went flat
# for eleven iterations, -36 +/- 11 Elo below zero4/iter024 at an equal clock. Two
# explanations fit and zero5 cannot separate them:
#
#   - **the simulation budget.** 3200 self-play sims was priced at ~-40 Elo in the sims
#     experiment (docs/TUNING.md), and the plateau gap is ~40 Elo.
#   - **window starvation.** ~0.28 positions per parameter, against zero3's 1.44.
#
# This branch changes the first and holds the second. That is why --games is 6,500 and not
# the usual 5,000: at 800 sims a game runs ~30 plies against zero5's ~37, so 5,000 games
# would bank ~150k records an iteration instead of ~190k and quietly shrink the window to
# zero4's starved 0.20 -- changing both suspects at once, and making a flat result mean
# nothing. 6,500 games holds records per iteration at zero5's level. Game count on its own
# was measured not to matter (12,000 vs 5,000 bought nothing), so it is not a confound.
#
# Reading the answer:
#   climbs  -> the 3200-sim budget was the ceiling, and the window is not (yet) binding.
#   flat    -> sims were not it; the window is the remaining suspect, and --window is next.
#
# The first few iterations are diluted by design: iter019 trains on 016-019, three of which
# are zero5's 3200-sim games. The window is pure 800-sim data from iter022, so judge the
# branch on iter022 onwards and give it at least ~8 iterations. At ~37 min an iteration
# (zero4 ran 800 sims at 128x10 in ~28 min for 5,000 games), ITERS=30 -- iterations 19-29,
# eleven of them -- is ~7 hours: one night.
#
# Branching is symlinks, the z2a method: `nn.zero` skips an iteration whose checkpoint exists
# and reuses a self-play directory carrying its COMPLETE marker, so a run seeded with zero5's
# first 19 checkpoints starts at iteration 19, warm from zero5/iter018. zero5's stage-A
# ladder rows for iter000-018 are linked into z5a's eval directory too -- same bytes, same
# measurement -- so `nn.ladder --run z5a` draws one trajectory with the branch visible in it.
#
#   ./run_z5a.sh                                  run it (resumable; re-run to continue)
#   ./stop_zero.sh z5a                            stop cleanly after the current iteration
#   ./zero_status.sh z5a                          watch it
#   RUN=z5a FROM=19 START=$HOME/.local/share/minihouse-zero/zero/zero5/checkpoints/iter018.pt \
#     ./run_zero5_eval.sh all                     measure it when it is done
set -uo pipefail
cd "$(dirname "$0")"

RUN="${RUN:-z5a}"; PARENT="${PARENT:-zero5}"; BRANCH="${BRANCH:-18}"
HOURS="${HOURS:-10}"; ITERS="${ITERS:-30}"
GAMES="${GAMES:-6500}"; WORKERS="${WORKERS:-8}"; SIMS="${SIMS:-800}"; OP="${OP:-6}"

D="${MINIZERO_DATA:-$HOME/.local/share/minihouse-zero}"
LOG="$D/zero/$RUN/run.log"
mkdir -p "$D/zero/$RUN/checkpoints" "$D/selfplay/$RUN" "$D/experiments/${RUN}_eval"

# --- the branch: idempotent, so re-running to resume does not disturb it ----------------
for i in $(seq -f "%03g" 0 "$BRANCH"); do
  src="$D/zero/$PARENT/checkpoints/iter$i.pt"
  [ -s "$src" ] || { echo "missing $src -- cannot branch at iter$(printf %03d "$BRANCH")" >&2; exit 1; }
  [ -e "$D/zero/$RUN/checkpoints/iter$i.pt" ] || ln -s "$src" "$D/zero/$RUN/checkpoints/iter$i.pt"
  sp="$D/selfplay/$PARENT/iter$i"
  if [ -e "$sp" ] && [ ! -e "$D/selfplay/$RUN/iter$i" ]; then ln -s "$sp" "$D/selfplay/$RUN/iter$i"; fi
  for f in "$D/experiments/${PARENT}_eval"/ladder_*_iter$i.json; do
    [ -e "$f" ] && [ ! -e "$D/experiments/${RUN}_eval/$(basename "$f")" ] \
      && ln -s "$f" "$D/experiments/${RUN}_eval/$(basename "$f")"
  done
done
# The window for the first new iteration must be complete, or it trains on a fraction of it.
for i in $(seq -f "%03g" $((BRANCH - 2)) "$BRANCH"); do
  [ -e "$D/selfplay/$RUN/iter$i/COMPLETE" ] \
    || { echo "selfplay/$RUN/iter$i has no COMPLETE marker -- the window would be short" >&2; exit 1; }
done

echo "=== zero run '$RUN' started $(date -Is): branch of $PARENT at iter$(printf %03d "$BRANCH"), 128x10, ${GAMES} games @ ${SIMS} sims, opening-plies ${OP}, deadline ${HOURS}h ===" | tee -a "$LOG"
./venv/bin/python -u -m nn.zero --run "$RUN" --iterations "$ITERS" --games "$GAMES" \
  --workers "$WORKERS" --sims "$SIMS" --opening-plies "$OP" \
  --channels 128 --blocks 10 --batch 128 --window 4 \
  --max-positions 1000000 --epochs 2 --train-batch 256 --lr 2e-3 --eval-every 0 \
  --seed 5 --deadline-hours "$HOURS" 2>&1 | tee -a "$LOG"
echo "=== zero run '$RUN' finished $(date -Is) ===" | tee -a "$LOG"
