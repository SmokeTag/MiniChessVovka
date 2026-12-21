# Tuning the zero loop

What has actually been measured about the self-play loop, what it settled, and what is
still open. `docs/ZERO.md` describes how the neural engine works; this describes how its
settings were chosen and how to choose the next one.

Measured on 2026-09-05/06 against run zero2's plateau, and on 2026-09-07 against run
zero4's, on 2026-09-10 against run zero5, and on 2026-09-12 against run zero6. Raw artefacts
live under
`$MINIZERO_DATA/experiments/{sims_vs_games,zero3,capacity,equal_time,zero4_eval,zero5_eval,zero6_eval}/`,
one JSON per match.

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

## Reading a run, iteration by iteration

`eval_zero.sh` + `nn/ladder.py` are the instrument that applies the rule above to every
checkpoint a run wrote, rather than to whichever one it finished on. Written for zero5
(as `run_zero5_eval.sh`); it takes any run in `zero_runs.conf`, and a branch is measured
from its first own iteration against the checkpoint it branched from.

```bash
./eval_zero.sh zero5 a                   # every checkpoint x 4 rungs, 6 at a time
./eval_zero.sh zero5 ladder              # nn.ladder: the trajectory, the fits
./eval_zero.sh zero5 b                   # decisive matches on stage A's winner, run alone
./eval_zero.sh zero5 all                 # A, then B/C/D on the winner
```

Four things about it are decisions, not defaults:

- **Four rungs, because a from-scratch run outgrows any single opponent.** zero4 started
  warm and one opponent sufficed; zero5/iter000 reads 0.100 against zero4/iter024, which
  is the bottom of the usable scale. `d2` carries the first iterations, `z4` carries the
  last, and both are expected to be uninformative at the other end. Same argument as
  `nn/evaluate.py`'s ladder. `random` is dropped: zero5/iter000 already scores 1.000.
- **The primary rung is zero4/iter024, not zero3/iter046** — because zero5 and zero4 are
  both 128x10, so at a matched simulation count they cost the same per move (measured
  1.06x). The stated bar is answerable head-to-head **with no equal-time conversion**,
  which zero4's own eval could not do. Alpha-beta **d4** turns out to be a second
  clock-matched rung for free, at ~1.0x, and it sits outside the network family. The
  rule underneath is "the bar is the network of the run's size", so a 64x6 run (zero6)
  is judged against zero3/iter046 and zero4 becomes its cross rung. See zero6 below.
- **Stage A runs parallel, so its clocks are contended and are not equal-time claims.**
  Only its scores are read; stage B re-measures the winner alone.
- **The ladder budget stays at 400 simulations** even for a run that self-played at 3200,
  so the trajectory can be laid beside zero3, zero4 and the capacity ladder. Whether that
  under-reads a deeply-trained network is stage D's separate question.

`nn.ladder` fits Elo (not score — score compresses at the ends) against iteration and
prints the slope, its *t*, and the check that convicted zero4: **the ladder's scatter
against the binomial noise floor its game count implies.** It refuses to print a
crossing date when |*t*| < 2, because dividing a noise-sized slope into the distance
remaining always yields a number — zero4's flat tail "predicts" parity in three
iterations. It also refuses to name a best checkpoint from a partial ladder. Two fits
are shown, all-points and tail: a from-scratch curve is concave, so the all-points slope
over-predicts, and a large disagreement means the run is still in its steep phase and
neither line is a forecast.

## Training loss does not predict strength

Four independent demonstrations, the last of them extreme:

| what happened | loss | strength |
| --- | --- | --- |
| 96x8 vs 64x6 on zero2's window | 0.09 nats better | 0.510, dead level |
| iteration 19 at 3200 sims | policy 1.0387 -> 1.0077 | **-43 Elo** |
| zero3, 28 iterations | value MAE 0.3986 -> 0.3079 | +20 Elo |
| 128x10 at 18 epochs vs 6 | value MAE 0.3296 -> 0.2310 (**-30%**) | **-28 Elo** |
| zero4, 22 iterations | policy 1.124 -> 1.042 -> **1.072** | +2 +/- 11 Elo, flat throughout |

The fourth row is the one to remember: a 30% better value head that plays 28 Elo worse.
Anyone reading the curves alone would have shipped it. The fifth is the same lesson run
backwards -- zero4's loss improved for thirteen iterations and then decayed for eight, and
the board could not tell the two halves apart.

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

Still unmeasured: 1600 sims / 5000 games, the middle of that curve. It was arm `z2c` of
`run_sims_experiment.sh`, which never ran; the script is in git history.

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

## Run zero4: 128x10 in the loop, and what it cost

Measured 2026-09-07, after zero4 finished: 22 trained iterations (003-024; 000-002 are the
seeded warm start and are byte-identical), 110,000 games, 11.03 hours, 128x10 at the
settings above. Raw artefacts in `$MINIZERO_DATA/experiments/zero4_eval/`, one JSON per
match; driver was `run_zero4_eval.sh` (in git history).

**The run gained nothing.** Every checkpoint played 400 games against zero3/iter046:

| | |
| --- | --- |
| iter003 (warm start, not trained by this run) | 0.507 |
| iter024 (final) | 0.505 |
| trend across all 22 | **+0.37 +/- 0.40 Elo/iteration** (t = 0.93) |
| scatter across the ladder | sd 0.0171, **below** the 0.0250 binomial noise floor |

and the direct version, iter024 against its own starting checkpoint over 1,000 games:
**0.503, +2 +/- 11 Elo.** Twenty-two iterations of self-play moved the network by less
than the training-seed noise floor.

Nothing internal explains it. Policy entropy held at 1.06-1.11 (no collapse), colours came
out 2004/2006 at iter024, draws ran ~20% so `--opening-plies 6` was working, and each
iteration banked ~150k records. The loss did what this document keeps warning it does: it
fell from 1.124 to 1.042 through iter016 and then **rose back to 1.072** by iter024, while
strength did nothing in either direction.

### At equal time it is a regression

Decisive matches, each run alone so the clocks are trustworthy:

| match | games | score | Elo | ms/move | needs | margin |
| --- | --- | --- | --- | --- | --- | --- |
| iter024 vs zero3/iter046 | 1000 | 0.495 | -3 +/- 11 | 1.40x | +34 | **-37** |
| iter024 vs v0.4 (iter018) | 600 | 0.510 | +7 +/- 14 | 1.37x | +32 | -25 |
| iter024 vs alpha-beta d4 | 400 | 0.635 | +96 +/- 18 | 0.81x | -21 | +118 |
| iter024 vs alpha-beta d6 | 200 | 0.532 | +23 +/- 25 | **0.08x** | -- | -- |

**And the conversion under-reads the penalty.** `70*log2(K)` is a threshold, not a
measurement, so stage C ran the equal-time question directly -- hand the cheaper 64x6 more
simulations until the two clocks meet:

| | opponent sims | measured ms ratio | score | Elo |
| --- | --- | --- | --- | --- |
| iter024 vs zero3/iter046 | 600 | **0.97x** (matched) | 0.422 | **-54 +/- 14** |
| iter024 vs zero3/iter046 | 800 | 0.74x (over-paid) | 0.412 | -62 +/- 14 |

At a genuinely equal clock zero4's 128x10 is **~54 Elo below** zero3's 64x6. The conversion
predicted -37, so it under-read by 17 Elo: **when a result matters, buy the clock match with
`--opponent-sims` rather than converting.** `zero3/iter046 remains the strongest network the
project has.`

The one thing that did hold up is the bar the project actually set: iter024 beats alpha-beta
depth 6 while spending **one twelfth** of depth 6's wall clock. That needs no conversion to
read, and it is true of this whole family of networks, not of zero4 in particular.

### The likely cause: `--window 4` starves a 3M-parameter network

This is not zero2's plateau -- the opening funnel was fixed and the diversity numbers show
it. What changed with the network size, and was never re-examined, is how much data an
iteration trains on:

| run | network | params | window contents | positions per parameter |
| --- | --- | --- | --- | --- |
| zero3 | 64x6 | 480,910 | ~690,000 | **1.44** |
| zero4 | 128x10 | 3,009,614 | ~600,000 | **0.20** |

The capacity ladder already named data volume as the binding constraint for large networks,
and it named it at **1.2M** positions, where 5.6M-parameter 160x12 "can only memorise".
zero4 ran a 3.0M-parameter network on **half** of that. `--window 4` has never been
measured; it was inherited from zero1, where it was sized for a network a sixth as large.
128x10 also generates games 2.6x slower in the loop (3.1 games/s against zero3's 8.2, so
28.7 min an iteration against 11.3), which shrinks the window further per unit of wall
clock -- the two effects compound.

**In Elo per hour, which is the metric that matters for a loop:** zero3 returned 3.81. zero4
returned 0.2, with an upper bound around 1.2. Whatever 128x10 is worth at equal time in a
one-off match, inside the loop it has so far bought nothing and cost 2.6x.

### What this implies for the next run

- **Do not raise self-play simulations.** It would cut games per hour ~3x and so shrink the
  window again, on the run whose window is the leading suspect. The 800-sim result stands
  and this makes it stronger.
- **Measure `--window` before anything else.** It is the cheapest untested knob and the only
  one whose neglect has a mechanism behind it. `--window 8` at 128x10 restores roughly
  zero3's positions-per-parameter; `--window 12` exceeds it.
- **A from-scratch 128x10 would inherit this problem and pay ~500 Elo for the privilege.**
  Fix the window first, on a warm start, where an iteration's gain is readable.

## Run zero5: 128x10 from random weights at 3200 simulations

Run against the measured grain on purpose -- 3200 self-play sims had been priced at ~-40
Elo, a cold start at ~-500, and 128x10 in the loop at +2 over 22 iterations -- because none
of those had been tested in this combination. The bar it was given: **beat zero4 within
30-45 iterations.** It ran iter000-018 (5,000 games an iteration, window 4, 2 epochs, ~2.8 h
an iteration) and was measured with `eval_zero.sh` in full: 76 ladder matches and 12
decisive ones. Raw artefacts in `$MINIZERO_DATA/experiments/zero5_eval/`.

**It did not reach the bar, and stopped heading toward it at iter008.**

### Fast, then flat

Against zero4/iter024, the equal-clock rung, 400 games a point:

| | iter000 | iter002 | iter004 | iter006 | iter008 | iter010-018 |
| --- | --- | --- | --- | --- | --- | --- |
| score | 0.075 | 0.265 | 0.343 | 0.366 | 0.422 | 0.417-0.474 |
| Elo | -436 | -177 | -113 | -95 | -54 | pooled **-46** |

The cold start was far cheaper than "~500 Elo" suggested: most of it came back in eight
iterations, and the best checkpoint beats iter000 by **+364 +/- 18** over 1,000 games --
against zero4's +2 +/- 11 for its whole run. Then every rung stops at once. From iter008:

| rung | slope, Elo/iter | pooled | scatter vs noise floor |
| --- | --- | --- | --- |
| zero4/iter024 | +0.9 +/- 1.4 (t = 0.6) | 0.434, -46 | 0.0206 < 0.0248 |
| zero3/iter046 | -0.4 +/- 1.6 | 0.398, -72 | 0.0223 < 0.0346 |
| alpha-beta d4 | +0.6 +/- 1.7 | 0.607, +76 | 0.0232 < 0.0282 |
| alpha-beta d2 | -0.6 +/- 2.3 | 0.778, +218 | 0.0221 < 0.0294 |

No trend, and less spread than chance on all four -- zero4's signature, arrived at from
the other direction. Ten iterations past iter008 bought nothing, and cost 25.8 hours of self-play.

### The decisive matches

On iter015, the ladder's peak, each run alone:

| match | games | score | Elo | ms/move | needs | margin |
| --- | --- | --- | --- | --- | --- | --- |
| vs zero4/iter024 (**the bar**) | 1000 | 0.449 | **-36 +/- 11** | 1.04x | -- | -- |
| vs zero3/iter046, clock matched (opp 600 sims) | 600 | 0.366 | **-96 +/- 15** | 1.00x | -- | -- |
| vs zero3/iter046, same sims | 1000 | 0.434 | -46 +/- 11 | 1.46x | +38 | -84 |
| vs v0.4 (iter018) | 600 | 0.451 | -34 +/- 14 | 1.42x | +35 | -70 |
| vs its own iter000 | 1000 | 0.890 | +364 +/- 18 | 0.84x | -- | -- |
| vs alpha-beta d4 | 400 | 0.631 | +93 +/- 18 | 0.81x | -21 | +115 |
| vs alpha-beta d6 | 200 | 0.395 | -74 +/- 25 | **0.09x** | -- | -- |

The first row needs no conversion -- both sides are 128x10 at 400 sims -- and it is the
answer: **-36 Elo at an equal clock.** Against the record holder zero5 is ~40 Elo further
back than zero4 was (-96 against -54). zero5 still beats depth 4 comfortably, but loses to
depth 6 where zero4/iter024 read +23, both at about a twelfth of depth 6's clock.

Two reading notes. iter015 is a **winner's-curse pick**: 0.474 on the ladder, 0.449 over
1,000 games, and the plateau's checkpoints are statistically indistinguishable -- iter018
is as good a choice. And `nn.ladder`'s all-points fit read "+17 Elo, already there" for a
checkpoint that measured -49: a line through a curve that rose and then flattened sits
above its recent points. The reader now says so instead.

### The 400-sim ladder was not the wrong lens

zero5 self-played at 3200 sims while every eval runs at 400, which could under-read a
network shaped for a deeper tree. Stage D played the same pair at four budgets, both
sides matched, 200 games each:

| sims | 400 | 800 | 1600 | 3200 |
| --- | --- | --- | --- | --- |
| iter015 vs zero4/iter024 | 0.445 | 0.425 | 0.440 | 0.450 |

Flat. The monotone 0.400 -> 0.475 of a 20-game probe beforehand was noise. **Evaluating at
400 sims is sound even for a run trained at 3200**, and the 3200-sim budget bought nothing
that shows up at play time.

### What stopped it

Not separable from this run, and both suspects have a number attached:

- **The simulation budget.** 3200 self-play sims cost ~40 Elo in the sims experiment; the
  plateau sits ~40 Elo below zero4, which is the same network trained at 800.
- **The window.** ~0.28 positions per parameter -- more than zero4's 0.20 because 3200-sim
  games are longer, but a fifth of zero3's 1.44.

Run `z5a` (`./run_zero.sh z5a`) takes the first one: zero5 branched at iter018 and continued at
**800** sims, with games raised to 6,500 so that records per iteration -- and so the
window -- stay at zero5's level. Only the simulation budget changes. If it climbs, 3200 was
the ceiling; if it stays flat, the window is what is left.

**It climbed: 3200 was the ceiling.** z5a ran 30 iterations at ~40 min each, against zero5's
~2.8 h. On the zero4/iter024 rung it went from iter018's -49 to -4 by iter024, and then held
there, pooling -6 over iter024-029. Its best checkpoint, iter027, measured alone:

- **+62 +/- 11** against its own start, zero5/iter018, over 1,000 games at 0.98x. Ten zero5
  iterations at 3200 sims bought nothing; nine at 800 bought this.
- **+1 +/- 11** against zero4/iter024 at 1.01x. That is parity with the bar, not a win.
- **-51 +/- 14** against zero3/iter046 at a matched clock, where zero4 measured -54.

Two separate 128x10 runs at 800 sims have now stopped at the same level, about 50 Elo below
the 64x6 record at an equal clock.

One oddity, not followed up: from iter005 on, zero5 loses ~45 of 200 games to **depth-2**
alpha-beta, almost none of them drawn, while beating depth 4 at 0.61. A 2-ply search
should not take a quarter of the games from a network that out-plays a 4-ply one; the
likely candidate is a cheap drop tactic that 400 sims does not see and 2 plies always does.

## Run zero6: back to 64x6, from random weights

Started 2026-09-11, after z5a's 30 iterations. The choice is about what an experiment costs,
not a measurement. In the loop 128x10 plays ~3.1 games/s against 64x6's ~8.2, so every
experiment at 128x10 takes 2.6x the wall clock, and neither zero4 (-54) nor zero5 (-96) beat
zero3/iter046 at an equal clock. zero6 goes back to the cheap network so that tuning the
*settings* is fast. A bigger network is a separate question for later, answered at equal time.

zero6 also gives the project a clean baseline, which it did not have. Every 64x6 checkpoint
in the loop descends from zero2's funnelled openings, because zero3 branched from
zero2/iter018. zero6 runs the settled settings below from iteration 0, and it uses
64x6 at window 4, which is zero3's 1.44 positions per parameter. **A settings experiment is a
branch of it**: `BRANCH=zero6:N`, one setting changed, played head-to-head against the
checkpoint it branched from.

`./eval_zero.sh zero6 all` measures it against zero3/iter046 instead of zero4/iter024. Both
are 64x6 at the same sims, so the bar rung is clock-matched without any conversion. The bar
follows the run's `NET`, so a 64x6 branch of zero6 gets it too. The 128x10 moves to the
cross rung, and stage C inverts: **the 64x6 subject** gets 500 and 600 sims against
zero4/iter024 at 400. 600 is the clock match (~580 by the measured 1.45x), and 500 pays the
subject less, so a win there is not bought with extra time. That is the equal-time question behind this whole run: does the small
network, given the clock the big one spends, play better?

It ran iter000-054, in 8.1 hours of self-play at ~8 minutes an iteration. One zero5
iteration took 2.8 h. It was measured with `eval_zero.sh` in full: 220 ladder matches and
12 decisive ones.

**At equal time the small network beats the big one, and it gets within noise of the record
without clearing it.**

### Climb, then the same plateau

Against zero3/iter046, the equal-clock bar, 400 games a point:

| | iter000 | iter005 | iter010 | iter015 | iter020 | iter030-054 |
| --- | --- | --- | --- | --- | --- | --- |
| score | 0.074 | 0.296 | 0.365 | 0.404 | 0.439 | 0.455 |
| Elo | -440 | -150 | -96 | -68 | -43 | pooled **-31** |

The climb is over by about iter030. From there every rung stops:

| rung | slope, Elo/iter | pooled | scatter vs noise floor |
| --- | --- | --- | --- |
| zero3/iter046 | -0.1 +/- 0.3 | 0.455, -31 | 0.0139 < 0.0250 |
| zero4/iter024 | +0.5 +/- 0.4 | 0.465, -25 | 0.0197 < 0.0354 |
| alpha-beta d4 | +0.3 +/- 0.4 | 0.642, +101 | 0.0176 < 0.0289 |
| alpha-beta d2 | +0.4 +/- 0.4 | 0.796, +236 | 0.0132 < 0.0354 |

There is no trend, and less spread than chance on all four rungs. That is the signature of
zero4 and zero5, and 25 iterations of it bought nothing measurable.

A caution about the forecast. At iter039 the tail fit over iter020+ read +1.5 Elo/iter
(t = 4.3) and predicted the bar at about iter054. The 15 iterations after it are flat. A
tail window that starts on the bend of a concave curve is still fitting the bend, so a
significant *t* there is not a forecast.

**Then it stepped.** zero6 continued at the same settings to iter073, as the control for
branches of iter053. iter055-073 pools higher than iter030-054 on three rungs:

| rung | iter030-054 | iter055-073 |
| --- | --- | --- |
| zero3/iter046 | 0.455, -31 +/- 3 | 0.485, **-11 +/- 4** |
| zero4/iter024 | 0.465, -25 +/- 5 | 0.490, -7 +/- 6 |
| alpha-beta d4 | 0.642, +101 +/- 4 | 0.657, +113 +/- 5 |
| alpha-beta d2 | 0.796, +236 +/- 6 | 0.790, +230 +/- 7 |

Each stretch is flat inside itself (iter055-073 on the bar: +0.3 +/- 0.4 Elo/iter). No code
or setting changed: the last commit under `nn/` predates the run. The cause is unexplained.
What it settles is procedural. **Twenty-five flat iterations are not a ceiling**, so a
branch that beats the checkpoint it started from may only be buying what the parent would
have bought anyway.

### The decisive matches

On iter053, the ladder's peak at 0.489, each run alone:

| match | games | score | Elo | ms/move |
| --- | --- | --- | --- | --- |
| vs zero3/iter046 (**the bar**) | 1000 | 0.487 | **-9 +/- 11** | 1.01x |
| vs zero4/iter024, clock matched (subject 600 sims) | 600 | 0.539 | **+27 +/- 14** | 1.04x |
| vs zero4/iter024, subject 500 sims | 600 | 0.532 | +22 +/- 14 | 0.88x |
| vs zero4/iter024, same sims | 1000 | 0.500 | +0 +/- 11 | 0.72x |
| vs v0.4 (iter018) | 600 | 0.505 | +3 +/- 14 | 0.99x |
| vs its own iter000 | 1000 | 0.935 | +463 +/- 22 | 0.77x |
| vs alpha-beta d4 | 400 | 0.661 | +116 +/- 18 | 0.60x |
| vs alpha-beta d6 | 200 | 0.497 | -2 +/- 25 | **0.06x** |

- **The bar: close, not cleared.** -9 +/- 11 is the nearest any run has come to
  zero3/iter046 at an equal clock (zero4 -54, z5a -51, zero5 -96). But iter053 is a
  winner's-curse pick from a flat ladder. Its neighbours read about -35, and the pooled
  plateau is -31 +/- 6. Its true value is somewhere between those and -9.
- **The premise holds.** Given the clock the 128x10 spends, the 64x6 wins by +27 +/- 14, and
  by +22 even on 0.88x of that clock. This is consistent with the rest: zero4 and z5a are
  each about 50 below zero3 at equal time, and zero6 is about 25 above zero4. zero6 got
  there in 8 hours; the 128x10 took about 33 (zero5 plus z5a).
- It is level with depth 6 while spending a sixteenth of its clock (zero5 -74, z5a -19).

Stage D is flat again: iter053 against zero3/iter046 scored 0.497 / 0.468 / 0.477 / 0.460 at
400 / 800 / 1600 / 3200 sims, both sides matched, 200 games each. Every one is within its
+/-0.035.

### zero6 as the baseline

zero6 is the control, and after the step above it is used one way only. **A branch is
played against zero6 at the same iteration** (`./eval_zero.sh <branch> p`, which `all` runs
for any run with a `BRANCH`). It is not judged against its start, nor against a plateau
level read earlier. The noise it is judged against:

| measurement | resolution |
| --- | --- |
| one ladder point, 400 games | +/-22 |
| ladder pooled over 10 iterations | +/-6 |
| head-to-head, 1000 games | +/-11 |
| run-to-run (seed) noise, from the sims experiment | +/-7 |

The plan as of 2026-09-12:
- zero6 runs to iter073, which is 20 iterations past iter053.
- Settings experiments branch from **iter053**, the best-measured checkpoint, and run to
  iter073 as well, so every branch has a same-iteration control.
- Each branch gets at least 20 iterations. With window 4, the first 4 still train partly on
  zero6's data, so 16 of the 20 are the branch's own.
- A setting that changes what an iteration costs (games, sims) is reported per hour as well
  as per iteration.
- A branch has to beat zero6 at the same iteration by about +25 before it counts. Anything
  smaller needs a second seed.

The first branch is `z6a`: `--window 8`, iter054-073.

### The branches, and what each one bought

Every branch below is one setting changed, judged by stage P against its same-iteration
control (1000 games, +/-11) and by the ladder pooled over its last ~20 iterations (+/-5 on
the zero3 rung, +/-7 on zero4). The seed floor is +/-7, so a single branch needs about +25
before it counts on its own.

| run | change | from | control | stage P | pooled, zero3 rung | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| z6a | `--window 8` | zero6:53 | zero6 | +7 (it073), -10 (it099) | level | **null** |
| z6b | `--lr 5e-4` | zero6:73 | zero6 | +11 | +8 +/- 5 | small gain |
| z6c | z6b, seed 7 | zero6:73 | zero6 | +3 | +10 +/- 5 | repeats z6b |
| z6d | `--lr 1.25e-4` | zero6:73 | zero6 | +8 | **+13 +/- 5** (zero4: +28) | more than 5e-4 |
| z6e | default lr, seed 7 | zero6:73 | zero6 | -10 | -3 +/- 5 | **control was fair** |
| z6f | `--lr 3e-5` | zero6:73 | z6d | +6 | +2 +/- 5 | level: the dose has flattened |
| z6g | z6d + `--window 8` | zero6:73 | z6d | +13 | -6 +/- 5 | level; both still rising |
| z6m | main line: z6g to iter139 | z6g:99 | the record | see below | | **beat the record** |
| z6h | `--sims 1600` | z6g:99 | z6m | -8 | -1 +/- 5 | null, at 2x the cost |
| z6i | `--epochs 4` | z6g:99 | z6m | -7 | -11 +/- 5 | worse |
| z6j | `--epochs 1` | z6g:99 | z6m | -2 | -3 +/- 5 | level, no time saved |
| z6k | `--sims 400` | z6g:99 | z6m | **+39 +/- 11** | **+23 +/- 5** | **better, at 65% of the cost** |

**The learning rate was the plateau.** The loop trains with a constant AdamW rate and no
schedule, and zero2's "LR ruled out" was a loss sweep, which does not predict strength
(above). Games do: 5e-4 bought about +10 on two seeds, 1.25e-4 bought +13, and 3e-5 bought
the same as 1.25e-4. The replicated control (z6e, zero6's own settings on a second seed) is
level with zero6, so the three gains are not one unlucky control. Every branch at the low
rate was still rising at iter099 (about +0.7 Elo/iter on the bar), where zero6 had been
flat for 45 iterations.

**Window 8 is neutral at either rate.** z6a at 2e-3 and z6g at 1.25e-4 are both level with
their controls. It costs a minute of training an iteration, and stays in the main line only
as the tiebreak: z6g beat z6d head to head by +13, inside noise.

**The main line beat the record.** z6m, z6g continued to iter139, was confirmed against
zero3/iter046 on fresh openings (`--seed 7`; the arena's openings are fixed by the seed and
both players are deterministic, so a rerun on the default seed replays the same games):

| checkpoint | picked how | vs zero3/iter046, fresh openings | on the default openings |
| --- | --- | --- | --- |
| iter107 | ladder's best (winner's curse) | +34 +/- 11 | +29 +/- 11 |
| iter139 | last (no selection) | **+26 +/- 11** | |

It then flattened: iter107 is +3 over its start z6g/iter099, and the slope from iter100 is
+0.27 Elo/iter.

**More of an update does not help; less does.** 1600 sims is level with 800 at twice the
cost, so deeper targets did not pay under the old rate (3200, above) and do not pay under
the new one. 4 epochs is worse; 1 epoch is level and saves no real time, since training is
a small part of an iteration. The learning rate is the lever that mattered.

### 400 simulations: better, and cheaper

The user's call, against the intuition that more search makes better data. z6k is the
main line at `--sims 400`, from z6g:99, run to iter125 like z6h-z6j, with z6m/iter125 as the
same-iteration control. **It is the first stacked branch to clear +25 on its own:**

| match | games | score | Elo |
| --- | --- | --- | --- |
| iter125 vs z6m/iter125, both at 400 sims | 1000 | 0.556 | **+39 +/- 11** |
| iter125 vs z6m/iter125, both at **800** sims (the main line's own budget) | 1000 | 0.539 | +28 +/- 11 |
| iter125 vs zero3/iter046, fresh openings (`--seed 7`) | 1000 | 0.572 | **+50 +/- 11** |

The 800-sim rematch matters: a net trained at 400 could have been tuned to its own budget
and lose when both sides search deeper. It still wins, so the gain is in the network. The
ladder agrees, pooled over iter104-125 against z6m: +23 on zero3, +22 on zero4, +16 on d4,
and **+24 on d2**, the first thing in the project to move the depth-2 rung. And it is still
climbing at iter125 (+0.74 Elo/iter on the bar, +1.28 on d4), where z6m had flattened.

An iteration takes 5.2 minutes against the main line's 8.0, so per hour the gap is wider
still. But the comparison above is at equal iterations and equal games, so cost is not the
cause of the edge.

Why fewer sims trains better is not proven. What the self-play logs show, iter100-125:

| self-play at | draws | plies | top move's visit share | policy entropy |
| --- | --- | --- | --- | --- |
| 800 sims (z6m) | 33.9% | 27.7 | 0.778 | 0.68 |
| 400 sims (z6k) | 38.0% | 26.3 | 0.758 | 0.77 |

The 400-sim targets are softer and the games a little more varied. The candidates, which
400 sims changes together: softer targets carry more information per position than a
near-one-hot verdict; a shallower search amplifies the net's own errors less, which is the
same "smaller update" direction as the lr; and shallower play on both sides visits more
positions, including the tactical ones depth 2 wins on. Playout cap randomization (open
questions) is the experiment that separates them. It is the established direction
elsewhere too: KataGo trains most moves on a small search, and Gumbel AlphaZero trains on
very few simulations.

### 200 simulations, and the main line at it

z6n is 200 sims from the same branch point, judged against z6k at the same iteration:

| measure | result |
| --- | --- |
| iter125 head to head, both at 400 sims, 1000 games | +8 +/- 11 |
| iter125 head to head, both at **800** sims | +1 +/- 11 |
| ladder pooled iter104-125, zero3 rung | +15 +/- 5 |
| ladder, d4 | +16 +/- 7 |
| ladder, zero4 and d2 | level |
| minutes an iteration | 3.6 (z6k: 5.2, z6m: 8.0) |

Level or a little better, at 70% of the cost, so 200 is the setting. **The self-play sims
curve for 64x6 reads 3200 < 1600 = 800 < 400 <= 200**, with about +40 between 800 and 400
and a smaller, noisier step to 200. 100 has not been run.

z6n then continued in place to iter165 as the main line, and was confirmed against the
record on fresh openings (`night/night3.sh`, `--seed 7`):

| checkpoint | picked how | vs zero3/iter046, fresh | on the default openings |
| --- | --- | --- | --- |
| iter135 | ladder's best | **+83 +/- 11** | +79 +/- 11 |
| iter165 | last (no selection) | **+70 +/- 11** | |

iter135 also beat zero4/iter024 by +88 at 0.71x of its clock, depth 4 by +166 at 0.64x, and
depth 6 by +85 +/- 24 at 0.06x. **z6n/iter135 is the project's best network as of
2026-09-17.** Two weeks earlier the best 64x6 was about -30 to the record and every 128x10
was further behind.

And then it flattened. Over iter126-165 the bar rung reads -0.35 +/- 0.13 Elo/iter, and the
other three rungs are level, so the line has plateaued at about +75. The lever that lifted
zero6's plateau was the learning rate, so the first thing tried on this one is a drop to
3e-5 (`z6o`, from z6n:140, with z6n/iter141-165 as the control).

It did not lift it. z6o is +12 +/- 11 over z6n at iter165 and +9 +/- 5 pooled on the bar,
level on the other rungs, and flat itself. Together with z6f, **below 1.25e-4 the learning
rate buys nothing**, on a rising line or a flat one.

### Playout cap randomization: depth hurts the targets, not the games

400 and 200 sims changed two things together: the games self-play plays, and the policy
targets it writes. z6q separates them. It plays at 200 sims like z6n, but a quarter of the
moves get an 800-sim search, and only those write a policy target; the rest train the value
head alone. Same branch point and seed as z6n, which is the control:

| measure | z6q vs z6n |
| --- | --- |
| iter125 head to head, 1000 games | **-15 +/- 11** |
| pooled iter104-125, zero3 rung | -15 +/- 5 |
| d4 | -18 +/- 7 |
| zero4 | +8 +/- 7 |
| d2 | level |
| minutes an iteration | 5.2 vs 3.6 |

| self-play, iter100-125 | draws a batch | plies | top move's share of a target | target entropy |
| --- | --- | --- | --- | --- |
| z6n, 200 sims | 1,935 | 24.5 | 0.71 | 0.98 |
| z6q, 200 with 800 on a quarter | 1,835 | 26.5 | 0.76 | 0.77 |

The games are close to z6n's, and the targets are sharper, as designed. The result is
worse, level with z6k at 400. So **the 800-sim loss was not about the games 800 played. The
deeper targets themselves train worse here.** This fits the whole curve: every step that
made the targets sharper (1600, 800, now deep targets on cheap games) cost strength, and
every step that softened them (400, 200) bought it.

One confound is left: z6q writes a quarter as many policy targets. The sims curve, where
every record carries a target, already says depth alone hurts, so the confound is unlikely
to reverse the sign. The playout cap stays in the code, off by default.

### 100 simulations: the curve turns

z6p is 100 sims from the same branch point, with z6n (200) as the control:

| measure | z6p vs z6n |
| --- | --- |
| iter125 head to head, 1000 games | **-34 +/- 11** |
| pooled iter104-125, zero3 rung | -9 +/- 5 |
| zero4, d4 | -4 |
| d2 | -10 +/- 10 |
| minutes an iteration | 3.3 vs 3.6 |

Worse, and hardly cheaper, since at 100 sims training and overhead are most of an
iteration. **The self-play sims curve for 64x6 reads 3200 < 1600 = 800 < 400 <= 200 > 100.**

This also narrows the explanation. 100 sims writes softer targets than 200 and trains
worse, so softness alone is not the gain. The target has to be soft *and* come from a
search good enough to be worth copying. The policy-target temperature (`--target-temp`,
`TARGET_T`), which softens the 200-sim targets without weakening the search, is the test
of that: `z6r`, T = 2, with z6n as the control.

### Softening the targets by hand: much worse

z6r trains on each 200-sim target raised to 1/2 and renormalised, from the same branch
point and seed as z6n:

| measure | z6r vs z6n |
| --- | --- |
| iter125 head to head, 1000 games | **-125 +/- 15** |
| pooled iter104-125, zero3 rung | -68 +/- 5 |
| zero4 | -69 +/- 7 |
| d4 | -41 +/- 7 |
| d2 | -31 +/- 9 |
| own slope on the bar | -1.6 Elo/iter, still falling |

It does not settle anywhere. Self-play's own target entropy climbed from 0.88 at iter100
to 1.92 at iter125, against 2.82 for a uniform choice: a flatter target trains a flatter
prior, the search from a flatter prior spreads its visits wider, and the next target is
flatter again. The temperature is applied on top of that every iteration, so the loop
runs away towards uniform.

So **"softer targets train better" is wrong as stated.** The four results that bear on it:

| run | targets vs z6n's | result vs z6n |
| --- | --- | --- |
| z6q, 800-sim targets on 200-sim games | sharper | -15 |
| z6k, 400 sims | sharper | -8 (z6n is +8 over it) |
| z6p, 100 sims | softer | -34 |
| z6r, 200-sim targets at T=2 | much softer | -125 |

200 sims is best from both sides, and neither a sharper nor a softer target of any origin
beats it. Whatever 200 buys, it is not a direction on a sharpness axis. What is left is
the plainest reading: the target that trains best is the one from the search budget that
fits this network and this learning rate, and 200 is where that budget is for a 64x6.
The temperature stays in the code, default 1, and should not be used above it.

**A confound under all of it: the self-play batch.** Self-play evaluates leaves 128 at a
time (`--batch`, `BATCH` in `zero_runs.conf`), spread across the tree by virtual loss. At
200 sims that is about two rounds a move, close to breadth-first; at 100 it is one. The
arena plays at batch 16. Measured on 150 positions from z6n's self-play, fresh searches
with no noise and no tree reuse, against an 800-sim, batch-16 reference:

| search | target entropy | top move's share | same top move as the reference |
| --- | --- | --- | --- |
| 200 sims, batch 128 (self-play) | 1.71 | 0.54 | 82% |
| 200 sims, batch 16 | 1.15 | 0.65 | 85% |
| 800 sims, batch 16 | 0.79 | 0.75 | -- |

The batch flattens a 200-sim target far more than the sims do, and barely changes its top
move. So the best setting found, 200 sims at batch 128, is also a heavily diluted search,
and every point on the sims curve is partly a point on a batch curve. `z6s` (batch 32 at
200 sims, from the plateau) is the test.

## Settled settings

| knob | value | why |
| --- | --- | --- |
| `--opening-plies` | 6 | the funnel, above |
| `--sims` (self-play) | **200** | 400 beat 800 by +39 at equal iterations (z6k); 200 is level or better than 400 at 70% of its cost (z6n); 100 is -34 against 200 (z6p); 1600 is level with 800 at 2x (z6h); 3200 cost ~40 Elo |
| `--lr` | **1.25e-4** | constant, no schedule. 2e-3 was the plateau: 5e-4 +10, 1.25e-4 +13, 3e-5 no better (z6b-z6f) |
| `--games` | 5000 | 12000 buys nothing; 2000 was below the noise floor in zero1 |
| `--epochs` | 2 | 6 already overfits a 1.2M window; at the low lr, 4 is worse and 1 is level (z6i, z6j) |
| network | 64x6 **in the loop** | zero6 beats zero4/iter024 by +27 at equal time, in a quarter of the hours; see zero4 and zero6 above |
| `--window` | 8, but neutral | level with 4 at both learning rates (z6a, z6g); kept in the main line on a head-to-head tiebreak. Needs `MAXPOS=2000000` or the cap subsamples it back to 4 |
| eval | none in-loop | every checkpoint is saved; pick the best afterwards, since at +/-7 Elo the last is not reliably the best |

## Open questions

- **Playout cap randomization** (Wu 2019, *Accelerating Self-Play Learning in Go*). Play
  most moves at a low simulation budget and a minority at a high one, and record a **policy
  target only from the high-budget moves**; every position still contributes its value
  target from the game result. This separates *game dynamics* from *target quality*, which
  is exactly the confound in the 800-vs-3200 result above: if deep targets on 800-sim games
  help, the 3200-sim regression was about game length, and better targets are free. If they
  still hurt, deeper targets are genuinely bad here and the question is closed.
  **Measured, and no** (z6q, above): deep targets on cheap games are -15 against plain
  cheap ones. **Implemented** as `--full-sims N --full-frac p` on `nn.zero` and `nn.selfplay`
  (`FULLSIMS`/`FULLFRAC` in `zero_runs.conf`). A move is searched at `N` with probability
  `p` and at `--sims` otherwise; only the full searches write `visits`, and a record with
  empty `visits` trains the value head alone, with the policy loss averaged over the
  records that have a target. **Now the sharpest open question**, because 400 and 200
  sims beat 800 (z6k, z6n) and the candidate reasons cannot be told apart without it:
  cheap games with deep targets winning means the gain is game variety; losing means it
  is target softness. One confound to keep in mind: at `p = 0.25` an iteration writes a
  quarter as many policy targets, so a null result is also consistent with "fewer
  targets cost what deeper ones bought".

  Note what does *not* work, and why: giving one side more simulations than the other. It
  is one network playing both colours, so a deliberate strength gap makes `z` encode *which
  side had more search* rather than *whether the position is good*, which breaks the value
  target; and the weak side's positions get *worse* policy targets, not better. The useful
  axis is cheap-moves/expensive-targets, not strong-opponent/weak-learner.
- **Why every network loses ~20% of its games to depth 2 — SOLVED (2026-12-21).** It is
  not a tactical blind spot at all; it is the ceiling of the arena's unfiltered `2..8`-ply
  uniformly random opening walks. Forensic replay of all 36 losses of `v0.6` vs `d2` (200g,
  `--seed 11`, score `0.818`, pair outcomes 63 `W-W`, 36 `W-L`, 1 `W-D`, **0 `L-L`**)
  showed that **35 of 36 losses were already `-300cp` to `-1,000,000cp` before move 1**
  (30 down `>= 800cp`, 1 already forced mate, 4 down `300..800cp`), and the single remaining
  loss (`-291cp`) began with Black winning a rook on move 1 (`v0.6` matched `d4_best` for
  5 straight plies). Control check on the exact same 100 openings: **`alphabeta-d4` vs
  `alphabeta-d2` scores `0.833 ± 0.026` (`+162 =9 -29`)**. Because ~35% of unfiltered
  random openings are pre-decided `1–1` splits, every unfiltered arena match compresses Elo
  toward `0.500` by ~35%. Both `nn.arena` and `nn.selfplay` now accept
  `--max-opening-eval N` (depth-2 filter, off by default so legacy seeds stay reproducible;
  `OPEN_EVAL` in `zero_runs.conf`). Confirmed with `--max-opening-eval 250` (`--seed 11`,
  200g): **`v0.6` vs `d2` jumped from `0.818` (`+163 =1 -36`) to `0.988 ± 0.008`
  (`+197 =1 -2`, +759 Elo)**, and `v0.6` vs `v0.5(480)` read `0.525 ± 0.035` (`+84 =42 -74`,
  exact `1.00×` clock).
- **The sims curve is mapped for 64x6**: 3200 < 1600 = 800 < 400 <= 200 > 100 (z6h, z6k, z6n, z6p). Whether the optimum moves with network size is open.
- **A learning-rate schedule.** The rate is constant; every gain so far came from lowering it once. A decay, or a warm restart when a line flattens, is untested.
- **Depth 8 at equal time — CLEARED (2026-12-21).** `v0.6-minihouse-zero-v2` (`v2_64b/iter058`)
  at 16,000 sims beat alpha-beta depth-8 **`0.700 ± 0.102` (`+14 =0 -6`, +147 Elo)** over
  20 games (`--seed 11`) while spending **0.09×** of depth-8's clock (`365.5 ms` vs `4,095.9 ms`).
- **`--window` is answered for 64x6**: neutral at 4 vs 8 (z6a, z6g). Whether it starves a
  128x10 (zero4's suspect) is still open, and only matters if a big network comes back.
- **Data volume for large networks**, per the knee section -- zero4 turned this from a
  footnote into the leading explanation for a whole run.
- **Whether 128x10 belongs in the loop at all.** Answered for now by zero6: at equal time the
  64x6 wins (+27 +/- 14), after a quarter of the hours. Revisit only if a settings change
  lifts the 64x6 plateau and the question of a bigger network comes up again.
