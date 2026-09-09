#!/usr/bin/env bash
# zero5: 128x10 from random weights at 3200 simulations. The user's run.
#
# This one is deliberately against the measured grain, and the header should say so
# plainly rather than pretend otherwise. What the evidence says (docs/TUNING.md):
#
#   - 3200 sims cost ~40 Elo in self-play, three seeds, reproducible, not noise.
#   - from scratch spends ~500 Elo of ground that a warm start keeps for free.
#   - 128x10 in the loop returned +2 +/- 11 Elo over 22 iterations (zero4) and is
#     ~54 Elo behind zero3/iter046 at a matched clock.
#
# It is run anyway because those results are each one measurement in one regime, and
# none of them tested this combination from random weights. The bar the user set is
# explicit and worth writing down: **beat zero4 within 30-45 iterations.**
#
# The honest cost, measured 2026-09-07 on this machine at 128x10, 8 workers, batch 128:
#
#     800 sims   3.3 games/s   29.1 plies/game
#    3200 sims   0.58 games/s  42.3 plies/game     -> 5.75x per game
#
# So 5,000 games is ~2.4 h of self-play plus ~3 min of training: call it 2.5 h an
# iteration. 30 iterations is ~3.1 days, 45 is ~4.7 days. This is a multi-day run on a
# laptop, not an overnight one. It is resumable -- an iteration whose self-play dir and
# checkpoint both exist is skipped -- so suspending the machine costs only the iteration
# in flight, and re-running this script continues where it stopped.
#
# One thing the 3200-sim budget does *help*, which was not true when it was tested at
# 64x6: games are 45% longer, so an iteration banks ~211k records instead of ~150k, and
# the four-iteration window holds ~845k positions instead of zero4's ~600k. That is 0.28
# positions per parameter against zero4's 0.20 -- still well under zero3's 1.44, so this
# run does not escape the window-starvation diagnosis, but it is not as starved as zero4.
#
# Everything else is held at what zero3 and zero4 used, so the two changes from zero4 are
# the simulation budget and the cold start, and nothing else:
#   --opening-plies 6, --window 4, --epochs 2, 5,000 games, lr 2e-3, batch 256.
#
# --games is held at 5,000 specifically so that "iteration" means the same thing it meant
# in zero4 and the 30-45 iteration bar is a like-for-like comparison. Dropping to ~3,500
# would hold *records* constant instead and buy ~30% more iterations a day; that is the
# obvious knob if the run needs to go faster.
#
# From-scratch training at a non-default size only started working at e5adfb5 (today):
# nn.zero passed channels=64, blocks=6 as literals, so any from-scratch run silently
# trained a 64x6. zero4 escaped it by being warm-started, which takes its shape from the
# checkpoint it loads. **This run is exactly the case that was broken**, so the script
# checks the first checkpoint it writes and stops if the shape is not 128x10.
#
#   ./zero_status.sh zero5        watch it        ./stop_zero.sh zero5    stop it cleanly
set -uo pipefail
cd "$(dirname "$0")"

RUN="${RUN:-zero5}"; HOURS="${HOURS:-120}"; ITERS="${ITERS:-45}"
GAMES="${GAMES:-5000}"; WORKERS="${WORKERS:-8}"; SIMS="${SIMS:-3200}"; OP="${OP:-6}"
LOG="$HOME/.local/share/minihouse-zero/zero/$RUN/run.log"
mkdir -p "$(dirname "$LOG")"

echo "=== zero run '$RUN' started $(date -Is): 128x10 FROM SCRATCH, ${GAMES} games @ ${SIMS} sims, opening-plies ${OP}, deadline ${HOURS}h ===" | tee -a "$LOG"
./venv/bin/python -u -m nn.zero --run "$RUN" --iterations "$ITERS" --games "$GAMES" \
  --workers "$WORKERS" --sims "$SIMS" --opening-plies "$OP" \
  --channels 128 --blocks 10 --batch 128 --window 4 \
  --max-positions 1000000 --epochs 2 --train-batch 256 --lr 2e-3 --eval-every 0 \
  --seed 5 --deadline-hours "$HOURS" 2>&1 | tee -a "$LOG"
echo "=== zero run '$RUN' finished $(date -Is) ===" | tee -a "$LOG"
