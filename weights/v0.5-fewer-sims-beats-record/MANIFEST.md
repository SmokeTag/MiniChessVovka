# v0.5-fewer-sims-beats-record

z6n's iteration 135: a 64x6 trained at a quarter of the old learning rate and a quarter of
the old self-play search, and the first network to beat zero3/iter046 -- the best 64x6 for
the two weeks before it -- by a distance at equal time. It also beats every 128x10 the
project trained while spending less of the clock than they do.

The lineage is one line of self-play from random weights, with the settings changed on the
way: zero6 (2e-3, 800 sims, from random) to iter073; z6d/z6g (lr 1.25e-4, window 8) to
iter099; z6n (200 sims) from iter100. What each change bought is measured in
`docs/TUNING.md`.

| | |
| --- | --- |
| commit | `cb24c54` |
| run | `z6n`, iteration 135 |
| trained on | selfplay, 953,270 positions (window of 8 iterations, cap 2,000,000) |
| that iteration's games | 5,000 games, 119,646 records, 2.4 min of self-play |
| self-play search | 200 simulations a move |
| learning rate | 1.25e-4, constant AdamW, 2 epochs |
| network | 64 channels x 6 blocks |
| encoding | 24 planes, 2196 actions |
| value scale | 1.0 (game outcomes, already in [-1,1]) |
| train policy loss | 1.1211 |
| train value MAE | 0.3387 |
| policy entropy | 1.1201 |

## What it scores

All matches at 400 simulations a side for the network, clocks measured in the match.
`+/-` is one standard error.

| opponent | games | score | Elo | its clock vs the opponent's |
| --- | --- | --- | --- | --- |
| zero3/iter046, fresh openings (`--seed 7`) | 1000 | **0.618 +/- 0.015** | **+83** | 0.98x |
| zero3/iter046, the default openings | 1000 | 0.612 +/- 0.015 | +79 | 0.98x |
| zero4/iter024, a 128x10 | 1000 | 0.624 +/- 0.015 | +88 | 0.71x |
| v0.4-selfplay-beats-d6 (zero2/iter018) | 600 | 0.644 +/- 0.020 | +103 | 0.97x |
| its own start, z6g/iter099 | 1000 | 0.610 +/- 0.015 | +78 | 0.98x |
| alpha-beta depth 4 | 400 | 0.723 +/- 0.022 | +166 | 0.64x |
| alpha-beta depth 6 | 200 | 0.620 +/- 0.034 | +85 | **0.06x** |
| alpha-beta depth 2 (ladder, 200 games) | 200 | 0.840 | +288 | |

The 400-sim ladder over z6n/iter126-165 is flat, so this is a plateau checkpoint chosen
as the ladder's best on the zero3 rung, and its neighbours are within noise of it. The
last checkpoint of the line, iter165, scores 0.600 +/- 0.015 (+70) on the same fresh
openings without any selection.

## Restoring it

```bash
export MINIZERO_CHECKPOINT=$PWD/weights/v0.5-fewer-sims-beats-record/best.pt
./play.sh          # the Engine button now plays this checkpoint
```

`nn/backend.py` otherwise picks the newest `best.pt` under
`$MINIZERO_DATA/checkpoints/*/`, so without the environment variable a later training run
takes over the GUI. That is why these are here.

Checksums in `SHA256SUMS`; the files are mode 444 to make an accidental overwrite fail
loudly.
