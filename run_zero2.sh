#!/usr/bin/env bash
# The second tabula rasa run: random weights -> self-play -> train -> repeat, sized for
# days rather than a night. Resumable -- re-running continues from the last completed
# iteration, so a stop, a reboot or a deadline is not a lost run.
#
# What changed from run_zero_night.sh (zero1), and why:
#
#   sims       400 -> 800    zero1's search was the constraint, not its training. Each
#                            iteration now prints its own "search sharpness"; if that
#                            reads very low (a decided search) 800 is more than needed
#                            and the budget is better spent on games.
#   games     2000 -> 12000  zero1 dropped the evaluation gate on the AlphaZero paper's
#                            reasoning, which holds only when per-iteration improvement
#                            dominates noise. At 2000 games it did not -- iter021 vs
#                            iter023 was 29W-2D-29L. The fix is a bigger iteration, not
#                            a gate. ~45 minutes each on this machine.
#   workers     14 -> 8      Measured after the buffer-protocol fix: 8/16/24 workers give
#                            214/207/207 plies/s. The bottleneck moved from the GIL to
#                            the GPU, so more workers is now slightly worse.
#   max-pos   400k -> 1M     The replay window is *subsampled* to this cap, so leaving it
#                            at 400k would have thrown away most of the extra games and
#                            bought nothing. 1M is 3.4GB of a 12GB card; above that
#                            nn/train_zero.py streams from the host instead.
#   epochs       6 -> 2      Holds gradient steps per iteration near zero1's ~6,300 while
#                            each step sees three times the distinct data. Six epochs on
#                            a 1M-position window would be 23k steps on one buffer.
#   eval-every   3 -> 0      No arena inside the run. Every iteration's checkpoint is
#                            saved, so `python -m nn.evaluate --checkpoint <iterNNN.pt>`
#                            measures any of them afterwards and nothing is lost but live
#                            visibility -- which the free per-iteration diagnostics
#                            (policy entropy, value MAE, search sharpness) cover.
#
# Re-sized again at iteration 19, because the run had stopped improving: iter018 beat
# iter008 only 0.532 +/- 0.025 over 400 games, and 0.525 with 1600 sims a side, so the
# plateau was in the weights and not in a starved measurement. Learning rate, policy
# collapse and capacity were each tested against it and each ruled out -- a 96x8 network
# fits the same window 0.09 nats better and then plays the 64x6 one to 0.510 +/- 0.025.
#
#   sims      800 -> 3200   The only lever that measured positive. iter018 against its own
#                           weights at 800 sims: +76 Elo at 1600, +134 at 2400, +154 at
#                           3200, +189 at 5000, +234 at 10000. About 70 Elo a doubling
#                           with no knee anywhere, so the budget is bounded by what it
#                           costs in games rather than by where search stops paying.
#   games   12000 -> 5000   What 3200 sims costs at roughly 2.5h an iteration. Still 2.5x
#                           zero1's 2,000 -- the count that failed to beat noise, and the
#                           floor this trade has to stay above.
#
# And a correction to the "sims 400 -> 800" note above: search sharpness does not say
# whether the budget is enough. zero2 read a decided 24% and still lost 0.713 to four
# times the simulations. Sharpness is confidence, not correctness -- do not cut sims on it.
#
# Watch it with:  ./zero_status.sh zero2      Register a checkpoint:  python -m nn.evaluate
# Stop it with:   ./stop_zero.sh zero2        (after the current iteration, losing nothing)
set -uo pipefail
cd "$(dirname "$0")"

RUN="${RUN:-zero2}"
HOURS="${HOURS:-100}"
ITERS="${ITERS:-140}"
GAMES="${GAMES:-5000}"
WORKERS="${WORKERS:-8}"
SIMS="${SIMS:-3200}"

LOGDIR="$HOME/.local/share/minihouse-zero/zero/$RUN"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/run.log"

echo "=== zero run '$RUN' started $(date -Is) ===" | tee -a "$LOG"
echo "    ${ITERS} iters x ${GAMES} games @ ${SIMS} sims, ${WORKERS} workers, ${HOURS}h deadline" | tee -a "$LOG"

./venv/bin/python -u -m nn.zero \
  --run "$RUN" \
  --iterations "$ITERS" \
  --games "$GAMES" \
  --workers "$WORKERS" \
  --sims "$SIMS" \
  --batch 128 \
  --window 4 \
  --max-positions 1000000 \
  --epochs 2 \
  --train-batch 256 \
  --lr 2e-3 \
  --eval-every 0 \
  --seed 2 \
  --deadline-hours "$HOURS" 2>&1 | tee -a "$LOG"

echo "=== zero run '$RUN' finished $(date -Is) rc=$? ===" | tee -a "$LOG"
