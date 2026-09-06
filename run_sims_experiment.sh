#!/usr/bin/env bash
# Why iteration 19 went backwards: sims, games, or neither.
#
# zero2's iteration 19 was the first at 3200 sims / 5000 games and it measured -43 Elo
# against iter018, where the last 800-sim iteration measured +5. Two variables moved at
# once, so the result names no cause. Worse, both numbers are single samples of a step
# whose training window overlaps its predecessor's by 75% -- iter019's own games are
# ~16% of what it trained on -- so it is not established that a *re-run* of the same
# iteration would land within 43 Elo of itself.
#
# Three variants of iteration 19, each branched from iter018 and each differing from the
# real iter019 in exactly one thing:
#
#   z2n   trains on iter019's own self-play, different seed   -> the noise floor
#   z2a    800 sims, 5000 games                               -> sims, games held
#   z2c   1600 sims, 5000 games                               -> the middle of the curve
#
# Branching is symlinks: `nn.zero` skips an iteration whose checkpoint exists and reuses
# a self-play directory that carries its COMPLETE marker, so a run seeded with zero2's
# first 19 checkpoints starts at iteration 19 and trains on the same window 016-019.
# z2a and z2c keep --seed 2, so their self-play draws the same random stream as iter019
# and only the simulation budget differs. z2n uses --seed 7, so only the training seed
# and the replay subsample differ.
#
# Then every variant plays iter018 over the same 600 openings at 400 sims a side, next to
# two replicates of the numbers this whole question rests on.
#
# Resumable: a completed arm is skipped, a finished match is not replayed.
set -uo pipefail
cd "$(dirname "$0")"

OUT="$HOME/.local/share/minihouse-zero/experiments/sims_vs_games"
CK="$HOME/.local/share/minihouse-zero/zero"
mkdir -p "$OUT"
LOG="$OUT/run.log"
say () { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

PY=./venv/bin/python
COMMON="--iterations 20 --games 5000 --workers 8 --batch 128 --window 4
        --max-positions 1000000 --epochs 2 --train-batch 256 --lr 2e-3 --eval-every 0"

say "=== sims-vs-games experiment started ==="

# ---- the three arms, in cheapest-first order so a short night still buys something ----
arm () {  # $1 run  $2 sims  $3 seed  $4 timeout  $5 label
  if [ -e "$CK/$1/checkpoints/iter019.pt" ]; then say "arm $1 already done, skipping"; return; fi
  say "arm $1 ($5) starting"
  timeout "$4" $PY -u -m nn.zero --run "$1" --sims "$2" --seed "$3" $COMMON \
      >>"$OUT/$1.log" 2>&1
  local rc=$?
  [ -e "$CK/$1/checkpoints/iter019.pt" ] \
      && say "arm $1 done" || say "arm $1 FAILED (rc=$rc), see $OUT/$1.log"
}

arm z2n 3200 7 30m  "noise floor: iter019's own games, different training seed"
arm z2a  800 2 2h   "800 sims / 5000 games"
arm z2c 1600 2 210m  "1600 sims / 5000 games"

# ---- every variant against iter018, same 600 openings, 400 sims a side, in parallel ----
# Each match is one process and the GPU is ~3ms of a ~25ms ply, so five at once is CPU
# bound on 24 cores rather than a queue on the card.
match () {  # $1 name  $2 subject.pt  $3 opponent.pt
  if [ -e "$OUT/$1.json" ]; then say "match $1 already measured, skipping"; return; fi
  if [ ! -e "$2" ]; then say "match $1 skipped -- no $2"; return; fi
  $PY -u -m nn.arena --checkpoint "$2" \
      --opponent checkpoint --opponent-checkpoint "$3" \
      --sims 400 --opponent-sims 400 --games 600 --batch 16 --device cuda \
      --out "$OUT/$1.json" >>"$OUT/$1.log" 2>&1 \
      && say "match $1 done" || say "match $1 FAILED, see $OUT/$1.log"
}

say "arena block: five 600-game matches in parallel"
match armN_vs_018     "$CK/z2n/checkpoints/iter019.pt"   "$CK/zero2/checkpoints/iter018.pt" &
match armA_800_vs_018 "$CK/z2a/checkpoints/iter019.pt"   "$CK/zero2/checkpoints/iter018.pt" &
match armC_1600_vs_018 "$CK/z2c/checkpoints/iter019.pt"  "$CK/zero2/checkpoints/iter018.pt" &
match iter019_vs_018  "$CK/zero2/checkpoints/iter019.pt" "$CK/zero2/checkpoints/iter018.pt" &
match iter018_vs_017  "$CK/zero2/checkpoints/iter018.pt" "$CK/zero2/checkpoints/iter017.pt" &
wait

say "=== finished ==="
$PY - "$OUT" <<'SUMMARY' 2>&1 | tee -a "$LOG"
import glob, json, math, os, sys

out = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(out, "*.json"))):
    r = json.load(open(f))
    s, e = r["score"], r["stderr"]
    elo = 400 * math.log10(s / (1 - s)) if 0 < s < 1 else float("nan")
    rows.append((os.path.basename(f)[:-5], r["games"], r["wins"], r["draws"],
                 r["losses"], s, e, elo))

print()
print("%-22s %5s %14s %16s %8s" % ("match", "games", "+  =  -", "score", "Elo"))
print("-" * 70)
for n, g, w, d, l, s, e, elo in rows:
    print("%-22s %5d %14s %8.3f +/-%.3f %8.0f" % (n, g, "%d %d %d" % (w, d, l), s, e, elo))
print()
print("Read it as: armA/armC/iter019 are the sims curve at 5000 games (800/1600/3200).")
print("armN is the same iteration retrained -- whatever it differs from 0.500 by is the")
print("floor under all of the others. iter018_vs_017 is the original control, replayed.")
SUMMARY
