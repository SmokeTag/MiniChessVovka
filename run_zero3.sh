#!/usr/bin/env bash
# zero3: the same loop, with self-play that actually covers the game.
#
# zero2 plateaued at iteration 8 and every lever tested against it measured null --
# learning rate, policy collapse, capacity, training seed (+/-7 Elo), game count, and
# simulations (which measured *negative*: 3200 sims cost ~40 Elo against 800). The reason
# they all read null is visible in the data rather than the training. Across 5,000 games:
#
#     ply 2 holds     60 distinct positions       3,229 games open with the same move
#     ply 4 holds    246                          distinct/records flatlines at ~27%
#     46% of games are drawn
#
# The run had fit its own narrow distribution and there was nothing left in it to learn.
# Nothing you do to a network changes what a dataset does not contain.
#
# The fix is a short uniformly-random legal prefix per game (--opening-plies 6, drawn
# 0..6 so ~15% of games still open from the initial position). Measured on 300 games from
# iter018, against the identical run with the prefix off:
#
#     distinct positions   56.3% -> 87.5% of records      ply 4:  11.3% -> 68.6%
#     draw rate              46% -> 20%                   W/B:  107/55 -> 126/113
#     games/s               6.0 -> 7.5                    mean game 44.7 -> 35.5 plies
#
# The draw collapse is the bigger prize: 46% drawn games is a weak value signal, and it
# was itself a symptom of the funnel. Faster too, since decisive games are shorter.
#
# Branched from zero2's iter018 by symlink, so it starts at iteration 19 and its first few
# windows still hold zero2's narrow data -- that dilutes the change for ~4 iterations and
# then washes out. Everything else is held at the settings last night's arms established:
# 800 sims (3200 is worse), 5000 games (12000 buys nothing), window 4, 2 epochs.
#
# No gate: every checkpoint is saved and the morning picks the best with nn.evaluate.
# At +/-7 Elo of training noise the last checkpoint is not reliably the best one.
set -uo pipefail
cd "$(dirname "$0")"

RUN="${RUN:-zero3}"; HOURS="${HOURS:-11}"; ITERS="${ITERS:-70}"
GAMES="${GAMES:-5000}"; WORKERS="${WORKERS:-8}"; SIMS="${SIMS:-800}"; OP="${OP:-6}"
LOG="$HOME/.local/share/minihouse-zero/zero/$RUN/run.log"
mkdir -p "$(dirname "$LOG")"
echo "=== zero run '$RUN' started $(date -Is): ${GAMES} games @ ${SIMS} sims, opening-plies ${OP}, ${HOURS}h ===" | tee -a "$LOG"
./venv/bin/python -u -m nn.zero --run "$RUN" --iterations "$ITERS" --games "$GAMES" \
  --workers "$WORKERS" --sims "$SIMS" --opening-plies "$OP" --batch 128 --window 4 \
  --max-positions 1000000 --epochs 2 --train-batch 256 --lr 2e-3 --eval-every 0 \
  --seed 3 --deadline-hours "$HOURS" 2>&1 | tee -a "$LOG"
echo "=== zero run '$RUN' finished $(date -Is) ===" | tee -a "$LOG"
