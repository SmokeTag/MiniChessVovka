#!/usr/bin/env bash
# A second sample of the noise floor, once run_sims_experiment.sh has finished.
#
# The floor is the arm the whole experiment leans on -- if retraining iteration 19 on its
# own games moves strength as far as changing the simulation budget does, none of the other
# arms mean anything. One sample of it at +/-14 Elo is thin for that job, so this trains a
# third seed and plays it both against iter018 (comparable to every other arm) and directly
# against the first seed (the cleanest read there is: same data, same window, two seeds).
set -uo pipefail
cd "$(dirname "$0")"

OUT="$HOME/.local/share/minihouse-zero/experiments/sims_vs_games"
CK="$HOME/.local/share/minihouse-zero/zero"
PY=./venv/bin/python
say () { echo "[$(date +%H:%M:%S)] (addendum) $*" | tee -a "$OUT/run.log"; }

# Wait for the main experiment rather than competing with it for the card.
while ! grep -q "=== finished ===" "$OUT/run.log" 2>/dev/null; do sleep 60; done
say "main experiment finished, starting second noise-floor seed"

if [ ! -e "$CK/z2n2/checkpoints/iter019.pt" ]; then
  timeout 30m $PY -u -m nn.zero --run z2n2 --sims 3200 --seed 11 \
    --iterations 20 --games 5000 --workers 8 --batch 128 --window 4 \
    --max-positions 1000000 --epochs 2 --train-batch 256 --lr 2e-3 --eval-every 0 \
    >>"$OUT/z2n2.log" 2>&1
  [ -e "$CK/z2n2/checkpoints/iter019.pt" ] && say "arm z2n2 done" || say "arm z2n2 FAILED"
fi

match () {
  [ -e "$OUT/$1.json" ] && { say "match $1 already measured"; return; }
  [ -e "$2" ] && [ -e "$3" ] || { say "match $1 skipped -- missing weights"; return; }
  $PY -u -m nn.arena --checkpoint "$2" \
      --opponent checkpoint --opponent-checkpoint "$3" \
      --sims 400 --opponent-sims 400 --games 600 --batch 16 --device cuda \
      --out "$OUT/$1.json" >>"$OUT/$1.log" 2>&1 \
      && say "match $1 done" || say "match $1 FAILED"
}

match armN2_vs_018   "$CK/z2n2/checkpoints/iter019.pt" "$CK/zero2/checkpoints/iter018.pt" &
match armN_vs_armN2  "$CK/z2n/checkpoints/iter019.pt"  "$CK/z2n2/checkpoints/iter019.pt"  &
wait
say "=== addendum finished ==="
