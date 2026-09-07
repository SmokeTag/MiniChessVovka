#!/usr/bin/env bash
# Read run zero4: which checkpoint is best, and did 128x10 in the loop beat the incumbent?
#
# zero4 ran with no evaluation gate by design, so 22 trained checkpoints (iter003..024 --
# 000-002 are the seeded net_128x10.pt, byte-identical) have never been measured. This
# answers three questions in order, and the order matters because the first is cheap and
# the last is the one the project actually cares about.
#
#   A  ladder    every checkpoint vs zero3/iter046, 400 games @ 400 sims, 6 at a time.
#                Locates the peak. Run in PARALLEL, so its ms/move numbers are contended
#                and MUST NOT be used for any equal-time claim -- only the scores are read.
#   B  decisive  the best checkpoint vs iter046, v0.4 and alpha-beta, 1000/600 games,
#                run ALONE and serially so the clocks are honest.
#   C  equaltime the direct version of the equal-time bar: hand the cheaper 64x6 more
#                simulations until the two ms/move readings meet, rather than converting
#                a same-sims result through 70*log2(K).
#
# Results: $MINIZERO_DATA/experiments/zero4_eval/*.json, one per match. Resumable -- a
# match whose JSON exists is skipped.
set -uo pipefail
cd "$(dirname "$0")"

Z="$HOME/.local/share/minihouse-zero/zero"
OUT="$HOME/.local/share/minihouse-zero/experiments/zero4_eval"
PY="./venv/bin/python"
mkdir -p "$OUT"

Z4="$Z/zero4/checkpoints"
INCUMBENT="$Z/zero3/checkpoints/iter046.pt"
V04="weights/v0.4-selfplay-beats-d6/best.pt"

match() {  # match <name> <extra args...>
  local name="$1"; shift
  if [ -s "$OUT/$name.json" ]; then echo "skip $name (done)"; return 0; fi
  echo "--- $name"
  $PY -m nn.arena --sims 400 --batch 16 --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1 \
    || echo "!! $name FAILED (see $OUT/$name.log)"
}

stage_a() {
  echo "=== stage A: ladder vs zero3/iter046, 400 games, 6-way parallel ==="
  local n=0
  for i in $(seq -w 3 24); do
    match "ladder_iter0$i" --opponent checkpoint \
      --checkpoint "$Z4/iter0$i.pt" --opponent-checkpoint "$INCUMBENT" --games 400 &
    n=$((n+1)); [ $((n % 6)) -eq 0 ] && wait
  done
  wait
  echo "=== stage A done ==="
}

stage_bc() {  # takes the winning checkpoint path
  local best="$1" tag="$2"
  echo "=== stage B: decisive matches for $tag, run alone ==="
  match "best_${tag}_vs_zero3iter046" --opponent checkpoint \
    --checkpoint "$best" --opponent-checkpoint "$INCUMBENT" --games 1000
  match "best_${tag}_vs_v04" --opponent checkpoint \
    --checkpoint "$best" --opponent-checkpoint "$V04" --games 600
  match "best_${tag}_vs_own_start" --opponent checkpoint \
    --checkpoint "$best" --opponent-checkpoint "$Z4/iter003.pt" --games 1000
  match "best_${tag}_vs_d4" --opponent alphabeta --depth 4 --checkpoint "$best" --games 400
  match "best_${tag}_vs_d6" --opponent alphabeta --depth 6 --checkpoint "$best" --games 200

  echo "=== stage C: equal-time, incumbent given more simulations ==="
  for s in 600 800; do
    match "equaltime_${tag}_vs_zero3iter046_opp${s}" --opponent checkpoint \
      --checkpoint "$best" --opponent-checkpoint "$INCUMBENT" \
      --opponent-sims "$s" --games 600
  done
}

case "${1:-a}" in
  a)  stage_a ;;
  bc) stage_bc "$2" "$3" ;;
  *)  echo "usage: $0 a | bc <checkpoint> <tag>"; exit 2 ;;
esac
