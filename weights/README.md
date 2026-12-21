# Milestone network weights

Checkpoints worth being able to return to, tracked in git so they survive a retrain, a
cleaned-up data directory, or a lost machine.

| tag | what it is | val top-1 | vs random | vs depth-2 | vs depth-6, equal time |
| --- | --- | --- | --- | --- | --- |
| `v0.1-first-playable-net` | the first net a human played | 0.465 | 0.970 | ~0.08 | — |
| `v0.2-bootstrap-150k` | end of phase 2 | 0.508 | 0.985 | 0.185 | — |
| `v0.4-selfplay-beats-d6` | first pure-self-play net, and the first to clear the bar | n/a | 1.000 | 0.740 | **0.720** at 0.89x the clock |
| `v0.5-fewer-sims-beats-record` | 64x6 at a quarter of the lr and 200 self-play sims; +83 over the previous best 64x6 at equal time | n/a | — | 0.840 | **0.620** at 0.06x the clock |
| `v0.6-minihouse-zero-v2` | 64x6 V2 (sparse SE + 2-conv policy + WDL) from scratch in 59 iters (5.8h); beats v0.5 at 1.00x equal time, beats depth-6 at 0.06x, and beats **depth-8 (0.700)** at **0.09x** clock | n/a | — | 0.818 | **0.665** at 0.06x the clock (**0.700 vs d8** at 0.09x) |

The teacher-trained nets are scored by held-out top-1 against depth-8 labels; a self-play
net has no such label, so that column is empty for it on purpose rather than missing.

`v0.3-mcts-equal-time` has no directory here: it tagged the v0.2 weights unchanged, and
what it added was the search around them. `weights/v0.2-bootstrap-150k/best.pt` is what it
plays.

Each directory carries `best.pt`, the training `history.json`, a `MANIFEST.md` generated
from the checkpoint's own metadata (so no number here is hand-typed), and `SHA256SUMS`.
The weight files are mode 444, so an accidental overwrite fails loudly instead of quietly
replacing an artefact nobody can regenerate.

## Restoring one

By default, `nn/backend.py` picks the highest-version milestone under `weights/v*/best.pt`
(currently `v0.5-fewer-sims-beats-record`), falling back to `$MINIZERO_DATA/checkpoints/*/best.pt`.
To play an older milestone or an experimental run from `$MINIZERO_DATA/zero/`, override it:

```bash
export MINIZERO_CHECKPOINT=$PWD/weights/v0.2-bootstrap-150k/best.pt
./play.sh
```

## What goes here, and what does not

**Milestones only.** A checkpoint earns a directory here when someone wants to come back
to it: the first playable network, the end of a phase, a checkpoint that beat a gate.
Ordinary training output stays in `$MINIZERO_DATA/checkpoints/` and is expected to be
overwritten.

At ~1.9 MB a checkpoint this is plain git rather than LFS — a handful of milestones is
noise against the repository, and LFS would add a setup step to every clone for no gain
at this size. If this directory ever holds dozens of checkpoints, that trade has changed
and the answer is to prune it, not to grow it.

**A checkpoint is only loadable against the encoding it was trained with.** Every one
stamps the plane count and action space, and `nn/model.load_checkpoint` refuses a
mismatch rather than loading weights that would play nonsense. A change to
`engine_rs/src/encode.rs` invalidates everything here; that is the point of the stamp.

## A note on the eval readouts

Both networks carry a side-to-move bias inherited from their teacher set and neither
eval is a trustworthy position assessment — v0.1 reads +395cp at the opening position and
v0.2 +178cp, where a depth-8 search says +6. Read the moves, not the number.
`docs/ZERO.md` explains where the bias comes from.
