# v0.4-selfplay-beats-d6

zero2's iteration 18: the first network here trained **only on its own games** -- no
teacher, no alpha-beta labels anywhere in its ancestry -- and the first of any kind to
beat the alpha-beta engine at the project's actual bar, equal time control.

v0.3 tagged the *v0.2 bootstrap* weights with MCTS bolted on, and reached a dead heat with
depth 6. This is a different network by a different route: 18 iterations of self-play from
random weights, and it wins the same match outright while spending less time than its
opponent.

| | |
| --- | --- |
| commit | `fe45be0` |
| run | `zero2`, iteration 18 |
| trained on | selfplay, 1,000,000 positions (window of 4 iterations, subsampled) |
| that iteration's games | 12,000 games, 600,756 records, 1.5 h |
| network | 64 channels x 6 blocks, 482,604 parameters |
| encoding | 24 planes, 2196 actions |
| value scale | 1.0 (game outcomes, already in [-1,1]) |
| train policy loss | 1.0387 |
| train value MAE | 0.3986 |
| policy entropy | 1.0341 |

## What it scores

**The headline, at equal time.** 6,000 simulations against depth-6 alpha-beta, both clocks
measured in the same match:

| | |
| --- | --- |
| result | **0.720 +/- 0.032** over 200 games (+142 =4 -54) |
| Elo | **+164** |
| time per move | net 140 ms vs depth-6 158 ms -- **0.89x the clock** |
| mean game | 46 plies |

It wins while spending *less* time than the opponent, so the equal-time claim is
conservative rather than tuned to the boundary.

**The pinned battery** (`nn.evaluate`, 400 simulations -- a fixed budget, not equal time):

| rung | score | games | net ms | opponent ms |
| --- | --- | --- | --- | --- |
| random | 1.000 | 40 | 17 | 0.0 |
| alphabeta-d2 | 0.740 | 100 | 20 | 5.3 |
| alphabeta-d4 | 0.680 | 100 | 26 | 51.3 |
| alphabeta-d6 | 0.467 | 60 | 25 | 484.1 |
| anchor-v0.2 | 0.640 | 100 | 49 | 52.5 |

At 400 sims the network is given 1/19th of depth-6's clock, which is why that rung reads
0.467 there and 0.720 above. **Never read a rung without its ms/move.**

**Against its own lineage:** 0.507 +/- 0.020 vs iteration 17 (+286 =37 -277) -- roughly the per-iteration
gain of a run that had already plateaued, which is what makes this checkpoint a milestone
rather than a peak. See `docs/ZERO.md` and the plateau diagnosis: zero2 stalled because its
self-play had collapsed onto ~1,300 opening lines, not because of anything in the training.

## Restoring it

```bash
export MINIZERO_CHECKPOINT=$PWD/weights/v0.4-selfplay-beats-d6/best.pt
./play.sh          # the Engine button now plays this checkpoint
```

`nn/backend.py` otherwise picks the newest `best.pt` under
`$MINIZERO_DATA/checkpoints/*/`, so without the environment variable a later training run
takes over the GUI. That is why these are here.

Checksums in `SHA256SUMS`; the files are mode 444 to make an accidental overwrite fail
loudly.
