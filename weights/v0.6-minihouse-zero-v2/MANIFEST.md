# v0.6-minihouse-zero-v2

`v2_64b` iteration 58: the first full Minihouse Zero V2 milestone — 64×6 sparse-SE +
2-conv policy + 3-class WDL network trained from scratch in 5.8 hours (59 iterations total:
`v2_64` iter000–040 at `lr=5e-4`, branched to `v2_64b` iter041–058 at `lr=1.25e-4` carrying
AdamW moments), with file-mirror symmetry augmentation, Q-value target blending (`q_weight=0.25`),
cross-game batched self-play (`32` concurrent games/worker × intra-tree `batch=8`), and
MCTS V2 (`fpu_reduction=0.25`, MCTS-Solver, Zobrist eval cache, frozen-JIT CUDA inference).

It beats `v0.5-fewer-sims-beats-record` at exact `1.00×` equal time even when `v0.5` also
gets the MCTS V2 + frozen-JIT upgrades, beats legacy `v0.5` (MCTS V1) by +56 Elo before
counting the 1.35× JIT speedup, beats alpha-beta depth-6 at 0.06× wall clock (+119 Elo),
and beats **alpha-beta depth-8 (`+14 =0 -6`, 0.700) at 0.09× of depth-8's wall clock**.

| | |
| --- | --- |
| commit | `7f79ae2` |
| run | `v2_64` (iter000–040) -> `v2_64b` (iter041–058), iteration 58 |
| trained on | selfplay, 1,891,629 positions (window of 8 iterations, 2× file-mirror symmetry = 3.78M effective) |
| that iteration's games | 5,000 games, 243,379 records, 3.1 min of self-play (`1,317 plies/s`) |
| self-play search | 200 simulations/move, 4 workers × 32 concurrent games × intra-tree batch 8 |
| learning rate | 5e-4 (iter000–040) -> 1.25e-4 (iter041–058), persistent AdamW, 2 epochs, `q_weight=0.25` |
| network | 64 channels × 6 blocks, `arch="v2"` (sparse SE + 2-conv policy + WDL value, 0.58M params) |
| checkpoint format | 2 |
| encoding | 24 planes, 2196 actions |
| value scale | 1.0 (WDL expected outcome `P(W) - P(L)` in `[-1, 1]`) |
| train policy loss | 1.2121 |
| train value loss (WDL CE) | 0.4968 |
| train value MAE | 0.2344 |
| policy entropy | 1.2122 |

## What it scores

All matches at 400 simulations/move (except depth-8 at 16,000 sims), clocks measured inside
each match. `+/-` is one standard error.

| opponent | games | score | Elo | its clock vs the opponent's |
| --- | --- | --- | --- | --- |
| v0.5 (480 sims, both MCTS V2+JIT, `--seed 11`) | 600 | **0.520 +/- 0.020** | **+14** | **1.00x** (12.8 / 12.8 ms) |
| v0.5 (480 sims, both MCTS V2+JIT, `--seed 7`) | 200 | **0.540 +/- 0.035** | **+28** | 0.98x (12.8 / 13.0 ms) |
| v0.5 pooled across `--seed 7` & `--seed 11` | 800 | **0.525 +/- 0.018** | **+17** | **1.00x** |
| v0.5 (400 sims, legacy MCTS V1, `--seed 11`) | 200 | **0.580 +/- 0.035** | **+56** | 1.14x (vs JIT V1; faster than old eager V1) |
| v2_96w/iter016 (96×8 V2, 400 vs 480 sims, `--seed 7`) | 200 | **0.515 +/- 0.035** | **+10** | 0.99x |
| alpha-beta depth 2 (`--seed 11`) | 200 | 0.818 +/- 0.027 | +260 | 5.47x (11.6 / 2.1 ms) |
| alpha-beta depth 4 (`--seed 11`) | 200 | **0.760 +/- 0.030** | **+200** | **0.55x** (11.4 / 20.8 ms) |
| alpha-beta depth 6 (`--seed 11`) | 100 | **0.665 +/- 0.047** | **+119** | **0.06x** (11.8 / 202.4 ms) |
| **alpha-beta depth 8** (16k sims, `--seed 11`) | 20 | **0.700 +/- 0.102** | **+147** | **0.09x** (365.5 / 4,095.9 ms) |

## Restoring it

```bash
export MINIZERO_CHECKPOINT=$PWD/weights/v0.6-minihouse-zero-v2/best.pt
./play.sh                    # Pygame GUI (Engine -> network)
./bot_start.sh casual network # Chess.com bot
```

Checksums in `SHA256SUMS`; the files are mode 444 to make an accidental overwrite fail
loudly.
