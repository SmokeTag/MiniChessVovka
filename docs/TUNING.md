# Tuning the zero loop

What has actually been measured about the self-play loop, what it settled, and what is
still open. `docs/ZERO.md` describes how the neural engine works; this describes how its
settings were chosen and how to choose the next one.

Everything here was measured on 2026-09-05/06 against run zero2's plateau. Raw artefacts
live under `$MINIZERO_DATA/experiments/{sims_vs_games,zero3,capacity,equal_time}/`, one
JSON per match.

## The one rule

**Head-to-head games at equal time. Nothing else decides anything.**

Equal *simulations* is not the bar — a bigger network that thinks better per simulation but
fewer simulations per second may still be worse to play. The conversion is exact enough to
use as a threshold, because this engine's own simulation curve is ~70 Elo per doubling with
no knee out to 10,000 sims:

> A configuration costing **K** x the ms/move must win by **70·log2(K)** Elo at equal
> simulations just to break even at equal time.

`nn.arena` reports `subject_ms_per_move` and `opponent_ms_per_move` from within the same
match, so every result converts directly. **Never quote a score without its ms/move** --
the same iter018 weights read 0.467 against depth-6 at 400 sims and 0.720 at 6,000, and
both are correct, because at 400 sims depth 6 was given ~19x the wall clock.

Read costs from the match you are quoting, not from another one. Depth-6's cost was
measured at 484, 249 and 158 ms/move in three different matches; alpha-beta's cost depends
on the positions it is steered into.

## Training loss does not predict strength

Four independent demonstrations, the last of them extreme:

| what happened | loss | strength |
| --- | --- | --- |
| 96x8 vs 64x6 on zero2's window | 0.09 nats better | 0.510, dead level |
| iteration 19 at 3200 sims | policy 1.0387 -> 1.0077 | **-43 Elo** |
| zero3, 28 iterations | value MAE 0.3986 -> 0.3079 | +20 Elo |
| 128x10 at 18 epochs vs 6 | value MAE 0.3296 -> 0.2310 (**-30%**) | **-28 Elo** |

The last row is the one to remember: a 30% better value head that plays 28 Elo worse.
Anyone reading the curves alone would have shipped it.

The refinement that makes this usable: loss is a fair *ordinal* guide **within one dataset
and one procedure** -- it ranked the four capacity sizes correctly -- and is treacherous
**across** datasets or procedures. Every failure above is a cross-comparison. And because
`nn/train_zero.py` has no held-out split, more epochs cannot be checked for overfitting
from the curve at all; it keeps falling either way. The board is the only detector.

## What the plateau actually was

Run zero2 stopped improving at iteration 8. Learning rate, policy collapse, capacity,
training seed, game count and simulation budget were each tested and each came back null or
negative. They came back null because the problem was not in the training.

Every self-play game started from `setup_initial_board()`, so the only variety was
Dirichlet noise plus 12 plies of temperature-1 sampling from a visit distribution whose
max-prob is 0.78. Over one 5,000-game iteration:

| | |
| --- | --- |
| distinct positions at ply 2 | **60** |
| games opening with the same move | **3,229 of 5,000** |
| distinct positions at ply 4 | 246 (only 15 moves are legal at ply 0) |
| distinct/records past ply 12 | flat at ~27%, all of it inherited from the opening |
| distinct positions overall | 86,653 of 230,729 records (37.6%) |
| draw rate | **46%** |

A network that has fit that has nothing left to learn from it. **Nothing you do to a
network changes what a dataset does not contain**, which is the whole explanation for six
null results.

### The fix: `--opening-plies N`

Play `k` uniformly random legal moves before search takes over, `k` drawn per game from
`0..N`, so ~`1/(N+1)` of games still open from the true initial position. Default 0.
`nn/selfplay.py:opening_state()`. Measured at N=6, 300 games, against the identical run
with it off:

| | off | N=6 |
| --- | --- | --- |
| distinct positions | 56.3% of records | **87.5%** |
| distinct at ply 4 | 11.3% | **68.6%** |
| distinct at ply 8 | 30.1% | **84.2%** |
| draw rate | 46% | **20%** |
| W/B | 107/55 | 126/113 |
| games/s | 6.0 | **7.5-8.2** |
| mean game | 44.7 plies | 35.5 plies |

Three things the code will not tell you:

- **The prefix produces no records.** No search behind those moves, so no policy target.
- **`gs.ply` ends equal to `k`**, because the walk plays real moves on the Rust
  `GameState`. The progress and repetition planes stay truthful.
- **The ply histogram is what proves the flag is live**, not the diversity number: uniform
  `k` gives a 1:2:3:...:(N+1) ramp over plies 0..N. A first cut wired the argparse option
  but not the `generate()` call, and with a fixed seed both runs came back byte-identical.

The trade is real: random openings buy coverage with some unbalanced positions, so part of
that draw collapse is games decided by a bad random third move rather than by better play.
That is value-label noise. `k <= 6` with ~15% clean starts is what bounds it.

**What it bought: +20 Elo over 28 iterations, and 2.2x the Elo per hour** (zero2 1.75/h,
zero3 3.81/h) -- mostly because decisive games are shorter, so iterations ran 11.3 min
against zero2's 93. A real improvement, not the breakthrough the data change suggested.

## Simulations and games in self-play

Iteration 19 moved both at once and lost 43 Elo. Three variants of it, each differing in
exactly one thing, 600 games each against iter018:

| variant | self-play data | score | Elo |
| --- | --- | --- | --- |
| iter019 (seed 21) | 3200 sims / 5000 games | 0.438 | -43 |
| retrain (seed 26) | *the same* data | 0.430 | -49 |
| retrain (seed 30) | *the same* data | 0.448 | -36 |
| `z2a` (seed 21) | **800** sims / 5000 games | 0.492 | -6 |
| control, iter018 vs iter017 | 800 sims / 12000 games | 0.507 | +5 |

- **The training-seed noise floor is ~+/-7 Elo** (spread 13 across three seeds on identical
  data; the two retrains play each other to 0.477). Anything smaller than that is not a
  result.
- **Cutting games 12000 -> 5000 costs nothing measurable.**
- **Raising sims 800 -> 3200 costs ~40 Elo.** More search in self-play is *harmful* here,
  even though more search at play time is worth ~70 Elo a doubling.
- Mechanism candidate: at 3200 sims games run **49% longer** (68.6 vs 46.1 plies at the
  same game count), so `z` is a weaker label for early positions.

Still unmeasured: 1600 sims / 5000 games, the middle of that curve. `run_sims_experiment.sh`
runs it.

## Network size

Four sizes trained from scratch on **identical** data -- 1,200,700 positions sampled from
zero3 iterations 033-046, 6 epochs, lr 2e-3, batch 256 -- then played off, 600 games at 400
sims a side.

| size | params | policy loss | vs 64x6 | cost | needs | margin |
| --- | --- | --- | --- | --- | --- | --- |
| 64x6 | 480,910 | 1.2625 | -- | -- | -- | -- |
| 96x8 | 1,376,366 | 1.1863 | +27 | 1.06x | +6 | **+21** |
| **128x10** | 3,009,614 | 1.1274 | **+45** | 1.12x | +12 | **+34** |
| 160x12 | 5,601,838 | 1.0921 | +52 | 1.33x | +29 | +23 |
| 160x12 vs 128x10 | | | +4 | 1.19x | +17 | **-13** |

**128x10 is the sweet spot**, and the numbers compose (160-vs-64 = +52, 128-vs-64 = +45,
implying +7; measured directly, +4).

**Costs are far below what parameter counts suggest** -- predicted 1.16x/1.5x/1.84x from
GPU eval time, measured 1.06x/1.12x/1.33x -- because the MCTS tree dominates the clock, not
the network. Large networks are cheap here. This is also why the *earlier* 96x8 result
("no difference, at 1.2x the ms/move") was misfiled: +7 Elo at 1.2x needed +15, so it was a
**loss** at equal time, recorded as a tie.

**An earlier conclusion this overturned.** "Capacity does not matter" was measured on
zero2's funnelled window, where a bigger net has nothing extra to learn and correctly shows
nothing. Testing capacity on starved data is how you prove capacity does not matter.

### The knee is real, and 6 epochs was already too many

Retrained at 18 epochs on the same 1,200,700 positions:

| | epochs | policy | value MAE | 18-ep result |
| --- | --- | --- | --- | --- |
| 128x10 | 6 -> 18 | 1.1274 -> 0.9847 | 0.3296 -> 0.2310 | **-28 Elo** vs its 6-epoch self |
| 160x12 | 6 -> 18 | 1.0921 -> 0.9362 | 0.3181 -> 0.2115 | **-26 Elo** vs its 6-epoch self |
| 160x12@18 vs 128x10@18 | | | | +14, needs +17, margin **-2** |

160x12 fails to clear the bar at both budgets, so the knee is not a training artefact. And
more epochs made both sizes *worse* while every loss fell -- so the loop's 2 epochs per
iteration is not undertraining, and should be left alone.

The binding constraint for larger networks is **data volume**, not epochs: 160x12 has 5.6M
parameters against 1.2M positions and can only memorise. zero3 has ~4.9M records banked and
the loop mints ~173k more per iteration, so the size question may reopen from the data side.

### Capacity does not substitute for iteration

| | score | Elo | equal-time margin |
| --- | --- | --- | --- |
| 128x10 from scratch vs zero3 iter046 | 0.480 | -14 | -41 |
| 128x10 from scratch vs v0.4 (iter018) | 0.533 | +23 | -2 |
| 64x6 from scratch vs zero3 iter046 | 0.444 | -39 | -41 |

The architecture jump is worth +45; 28 iterations of self-play bootstrapping is worth +39.
**They compound.** A from-scratch big network is not a shortcut past the loop.

## Settled settings

| knob | value | why |
| --- | --- | --- |
| `--opening-plies` | 6 | the funnel, above |
| `--sims` (self-play) | 800 | 3200 costs ~40 Elo |
| `--games` | 5000 | 12000 buys nothing; 2000 was below the noise floor in zero1 |
| `--epochs` | 2 | 6 already overfits a 1.2M window |
| network | 128x10 | best equal-time margin; 160x12 never clears the bar |
| `--window` | 4 | unmeasured, inherited |
| eval | none in-loop | every checkpoint is saved; pick the best afterwards, since at +/-7 Elo the last is not reliably the best |

## Open questions

- **Playout cap randomization** (Wu 2019, *Accelerating Self-Play Learning in Go*). Play
  most moves at a low simulation budget and a minority at a high one, and record a **policy
  target only from the high-budget moves**; every position still contributes its value
  target from the game result. This separates *game dynamics* from *target quality*, which
  is exactly the confound in the 800-vs-3200 result above: if deep targets on 800-sim games
  help, the 3200-sim regression was about game length, and better targets are free. If they
  still hurt, deeper targets are genuinely bad here and the question is closed.
  Needs a per-move sim budget and a per-record "train policy on this one" flag in
  `play_game`. **This is the next experiment.**

  Note what does *not* work, and why: giving one side more simulations than the other. It
  is one network playing both colours, so a deliberate strength gap makes `z` encode *which
  side had more search* rather than *whether the position is good*, which breaks the value
  target; and the weak side's positions get *worse* policy targets, not better. The useful
  axis is cheap-moves/expensive-targets, not strong-opponent/weak-learner.
- **1600 sims / 5000 games**, the missing middle of the sims curve.
- **Depth 8 at equal time.** iter018 at 30,000 sims is level with depth-8 while spending
  0.36x its clock (8 games only). The matched-time match (~85,000 sims) has not been run.
- **`--window`** has never been measured. It was 4 in zero1 and has not moved since.
- **Data volume for large networks**, per the knee section.
