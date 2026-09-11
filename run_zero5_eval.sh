#!/usr/bin/env bash
# Read run zero5: what did 128x10 from random weights at 3200 sims actually buy, per iteration?
#
# zero5 runs with no evaluation gate, so every checkpoint it writes is unmeasured. This
# measures all of them, and it is deliberately NOT run_zero4_eval.sh with the paths
# swapped -- two things about zero5 make that script the wrong instrument.
#
#   1. **zero5 is from scratch, so a single opponent is a floor.** zero4 started warm and
#      read 0.507 against zero3/iter046 at its first trained checkpoint; zero5/iter000
#      reads 0.100 against zero4/iter024 and 0.133 against zero3/iter046. One strong
#      opponent compresses the early iterations of a from-scratch run against the bottom
#      of the scale, which is the failure `nn/evaluate.py` documents at length. So stage A
#      is a four-rung ladder, and the rung carrying the signal moves up as the run does.
#      Expect d2 saturated by the end and z4 near-floor at the start: that is the ladder
#      working, not games wasted.
#
#   2. **zero5 and zero4 are the same network size, which is a gift.** Both are 128x10, so
#      at a matched simulation count they cost the same per move -- measured 1.06x on
#      iter010 vs zero4/iter024. The project's bar for this run ("beat zero4 within 30-45
#      iterations") is therefore answerable **head to head with no equal-time conversion
#      at all**. zero4's own eval could not do this: it was comparing 128x10 against
#      zero3's 64x6, needed the 70*log2(K) conversion, and stage C then showed the
#      conversion under-read the penalty by 17 Elo. Here the bar is a direct match.
#      `z4` is therefore the primary rung, not `z3`.
#
# A second freebie, measured and not assumed: alpha-beta **depth 4** costs 33 ms/move
# against this network's 31 at 400 sims -- ~1.0x. So d4 is an equal-time rung against a
# non-network opponent, for free, and it is the success bar the whole project is stated
# against. `random` is dropped entirely: zero5/iter000 already scores 1.000 on it.
#
# Four stages, in cost order, and the order matters -- A is cheap and locates the peak,
# D is the one that could invalidate A's budget.
#
#   A  ladder    every checkpoint against four rungs. Run in PARALLEL, so its ms/move
#                readings are contended and MUST NOT be used for any equal-time claim.
#                Only the scores are read. Stage B re-measures the winner with honest clocks.
#   B  decisive  the best checkpoint against six references, run ALONE and serially.
#                Includes zero5/iter000 -- the direct "what did this run buy" measure,
#                which is the number zero4 failed (+2 +/- 11 Elo over 22 iterations).
#   C  equaltime the 64x6 record holder is cheaper per move, so hand it more simulations
#                until the clocks meet, rather than converting. zero4's stage C is why.
#   D  sims      **the zero5-specific question.** This run self-plays at 3200 simulations
#                while every eval in the project runs at 400. If zero5's policy is tuned
#                to a deeper search, the 400-sim ladder under-reads the entire run. A
#                20-game probe read 0.400/0.425/0.450/0.475 at 400/800/1600/3200 against
#                zero4/iter024 -- monotone, but far inside the noise at that game count.
#                This settles it at 200 games a budget.
#
# The ladder budget is 400 simulations and stays there even though self-play used 3200:
# every measurement in zero3, zero4, the capacity ladder and `nn/evaluate.py` was taken at
# 400, and a trajectory that cannot be laid beside them is worth much less. Stage D asks
# the budget question separately, which is the right shape for it.
#
# No rung touches book.db: `nn.arena` sets use_book=False before it builds a player, which
# gates both the probe and the store. The book is frozen at ply 12 and stays that way.
#
# Results: $MINIZERO_DATA/experiments/zero5_eval/*.json, one per match, plus a .log.
# Resumable at match granularity -- a match whose JSON exists is skipped, so adding
# iterations to the run and re-running stage A only measures the new ones.
#
#   MINIZERO_DATA=$(mktemp -d) SCALE=0.02 ./run_zero5_eval.sh all   1-min plumbing check
#   ./run_zero5_eval.sh a                 stage A, all checkpoints, 6 at a time
#   ./run_zero5_eval.sh a 4               ... 4 at a time (leaves room for a running zero5)
#   ./venv/bin/python -m nn.ladder        read the trajectory, fit the slope, extrapolate
#   ./run_zero5_eval.sh b                 stage B on the best checkpoint stage A found
#   ./run_zero5_eval.sh b iter008         ... on one you name instead
#   ./run_zero5_eval.sh c ; ./run_zero5_eval.sh d
#   ./run_zero5_eval.sh all               A, then B/C/D on A's winner
set -uo pipefail
cd "$(dirname "$0")"

RUN="${RUN:-zero5}"
Z="${MINIZERO_DATA:-$HOME/.local/share/minihouse-zero}/zero"
OUT="${MINIZERO_DATA:-$HOME/.local/share/minihouse-zero}/experiments/${RUN}_eval"
PY="./venv/bin/python"
SIMS="${SIMS:-400}"
BATCH="${BATCH:-16}"
# Multiplies every game count. Its only purpose is a fast plumbing check before you commit
# hours to the real thing: SCALE=0.02 runs the entire four-stage pipeline in about a
# minute, proving the paths, the pool, the naming, the winner-picking and the reader all
# work. The scores it produces are meaningless -- 8 games is +/- 0.18 -- and it writes into
# the same directory as a real run, so use a scratch MINIZERO_DATA for it.
SCALE="${SCALE:-1}"

CKPTS="$Z/$RUN/checkpoints"
BAR="$Z/zero4/checkpoints/iter024.pt"        # the run's stated bar; same 128x10, so equal time
RECORD="$Z/zero3/checkpoints/iter046.pt"     # the strongest net the project has; a 64x6
V04="weights/v0.4-selfplay-beats-d6/best.pt"
# What "own start" means in stage B. For zero5, its first trained checkpoint; for a branch,
# the checkpoint it branched from, which turns vs_own_start into "what did the branch buy".
START="${START:-$CKPTS/iter000.pt}"
# A branch's first own iteration. Stage A measures only from here, and the winner is picked
# only from here -- the inherited checkpoints are the parent's, already measured.
FROM="${FROM:-}"

mkdir -p "$OUT"
[ -d "$CKPTS" ] || { echo "no checkpoints at $CKPTS" >&2; exit 1; }

# --- one match -------------------------------------------------------------------------
games() {  # game count, scaled, kept even -- every opening is played with both colours
  awk -v n="$1" -v s="$SCALE" 'BEGIN{ g=int(n*s/2)*2; print (g<2?2:g) }'
}

# match <name> <subject-checkpoint> <arena args...>
match() {
  local name="$1" ck="$2"; shift 2
  if [ -s "$OUT/$name.json" ]; then echo "  skip $name (done)"; return 0; fi
  if [ ! -s "$ck" ]; then echo "  skip $name (no $ck)"; return 0; fi
  $PY -m nn.arena --sims "$SIMS" --batch "$BATCH" --checkpoint "$ck" \
      --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1 \
    || { echo "  !! $name FAILED -- see $OUT/$name.log"; rm -f "$OUT/$name.json"; return 1; }
  $PY - "$OUT/$name.json" "$name" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print("  %-28s %.3f +- %.3f  %4dg  %5.0fs  ms %4.0f/%4.0f = %.2fx" % (
    sys.argv[2], r["score"], r["stderr"], r["games"], r["seconds"],
    r["subject_ms_per_move"], r["opponent_ms_per_move"],
    r["subject_ms_per_move"] / max(1e-9, r["opponent_ms_per_move"])))
PY
}

iters() {  # every iterNNN.pt this run has written, in order
  ls "$CKPTS"/iter[0-9][0-9][0-9].pt 2>/dev/null | sed 's#.*/\(iter[0-9]*\)\.pt#\1#' | sort
}

# --- stage A: the trajectory ------------------------------------------------------------
# Four rungs, weighted by what each is for rather than equally.
#
#   z4  400g  the bar. Clock-matched by construction (both 128x10 at the same --sims), so
#             this score IS the equal-time answer. Carries the most games because it is
#             the rung the run is judged on and the one whose slope gets extrapolated.
#   d4  300g  ~1.0x the clock, measured. An equal-time rung against something outside the
#             network family, so a blind spot shared by every checkpoint in the project
#             cannot hide here.
#   z3  200g  continuity with the zero3/zero4 series, where every number was taken against
#             this checkpoint. A 64x6, so it needs the conversion -- read it as a series
#             position, and use stage C when the answer has to be exact.
#   d2  200g  the floor-breaker. iter000 reads 0.200 here against 0.100 on z4, and it costs
#             0.35 s/game. It exists so the first few iterations of a from-scratch run are
#             on the scale at all, and it is expected to saturate and stop mattering.
stage_a() {
  local jobs="${1:-6}" n=0 rc=0
  echo "=== stage A: ladder over $(iters | wc -l) checkpoints, $jobs at a time, $SIMS sims ==="
  echo "    (parallel: ms/move here is contended and is not an equal-time claim)"
  for it in $(iters); do
    local ck="$CKPTS/$it.pt"
    [ -n "$FROM" ] && [ "$((10#${it#iter}))" -lt "$FROM" ] && continue
    for spec in \
        "z4:400:--opponent checkpoint --opponent-checkpoint $BAR" \
        "d4:300:--opponent alphabeta --depth 4" \
        "z3:200:--opponent checkpoint --opponent-checkpoint $RECORD" \
        "d2:200:--opponent alphabeta --depth 2" ; do
      local rung="${spec%%:*}" rest="${spec#*:}"
      local games="${rest%%:*}" args="${rest#*:}"
      [ -s "$OUT/ladder_${rung}_${it}.json" ] && continue
      while [ "$(jobs -rp | wc -l)" -ge "$jobs" ]; do wait -n 2>/dev/null || true; done
      match "ladder_${rung}_${it}" "$ck" --games "$(games "$games")" $args &
      n=$((n+1))
    done
  done
  wait
  echo "=== stage A done: $n matches run. Read it with: $PY -m nn.ladder --run $RUN ==="
}

# --- picking the winner -----------------------------------------------------------------
# The best checkpoint on the z4 rung. `nn.ladder --best` prints one bare iteration name and
# nothing else, and refuses if stage A has not covered every checkpoint -- picking a peak
# from a partial ladder is how you crown whichever iteration happened to be measured.
best_iter() {
  $PY -m nn.ladder --run "$RUN" --best ${FROM:+--from "$FROM"} 2>/dev/null
}

resolve_best() {
  local it="${1:-}"
  [ -n "$it" ] || it="$(best_iter)"
  [ -n "$it" ] || { echo "no winner: run stage A first, or name a checkpoint" >&2; exit 1; }
  [ -s "$CKPTS/$it.pt" ] || { echo "no checkpoint $CKPTS/$it.pt" >&2; exit 1; }
  echo "$it"
}

# --- stage B: the decisive matches -------------------------------------------------------
# Run alone and serially. Stage A's clocks are contended; these are the ones to quote.
# `vs_own_start` is the number that matters most: iter024-vs-iter003 is how zero4 was
# convicted of gaining nothing, and it is the same question asked of this run.
stage_b() {
  local it; it="$(resolve_best "${1:-}")"
  local ck="$CKPTS/$it.pt"
  echo "=== stage B: decisive matches for $it, run alone (clocks here are honest) ==="
  match "best_${it}_vs_bar_zero4iter024" "$ck" --games "$(games 1000)" \
    --opponent checkpoint --opponent-checkpoint "$BAR"
  match "best_${it}_vs_record_zero3iter046" "$ck" --games "$(games 1000)" \
    --opponent checkpoint --opponent-checkpoint "$RECORD"
  match "best_${it}_vs_v04" "$ck" --games "$(games 600)" \
    --opponent checkpoint --opponent-checkpoint "$V04"
  match "best_${it}_vs_own_start" "$ck" --games "$(games 1000)" \
    --opponent checkpoint --opponent-checkpoint "$START"
  match "best_${it}_vs_d4" "$ck" --games "$(games 400)" --opponent alphabeta --depth 4
  match "best_${it}_vs_d6" "$ck" --games "$(games 200)" --opponent alphabeta --depth 6
  echo "=== stage B done ($it) ==="
}

# --- stage C: equal time against the record holder ---------------------------------------
# Only zero3/iter046 needs this. It is a 64x6 and ran at 22 ms/move against this network's
# 32 (~1.45x), so a same-sims score flatters zero5 by roughly 70*log2(1.45) = 37 Elo. zero4
# learned not to trust that arithmetic: its conversion predicted -37 and the matched-clock
# match read -54. So buy the clock match instead. The bar rung (1.06x) and d4 (1.0x) are
# already matched and are deliberately absent from this stage.
stage_c() {
  local it; it="$(resolve_best "${1:-}")"
  local ck="$CKPTS/$it.pt"
  echo "=== stage C: equal time vs zero3/iter046 -- the 64x6 given more simulations ==="
  for s in 600 800; do
    match "equaltime_${it}_vs_record_opp${s}" "$ck" --games "$(games 600)" \
      --opponent checkpoint --opponent-checkpoint "$RECORD" --opponent-sims "$s"
  done
  echo "    read the row whose measured ms ratio is nearest 1.00x; the others bracket it"
  echo "=== stage C done ($it) ==="
}

# --- stage D: was 400 simulations the wrong lens? ----------------------------------------
# The one question that is specific to this run. zero5 self-plays at 3200 sims; zero4, its
# opponent here, self-played at 800. Both sides get the same budget in each match, so what
# moves across the rows is not "more search wins" -- it is whether zero5's policy is shaped
# for a deeper tree than the ladder gives it.
#
# If the score climbs with the budget, stage A under-reads this run and the honest headline
# is the 3200-sim row, not the 400-sim one. If it is flat, the ladder is sound and the
# 3200-sim self-play budget bought nothing that shows up at play time -- which is itself the
# expected answer, since the sims experiment already priced 3200 at -40 Elo in the loop.
#
# 200 games a row: +/- 0.035, ~24 Elo. Enough to see a trend across four budgets, not enough
# to call any single row against 400. 3200 costs 6.4 s/game, so this stage is ~35 minutes.
stage_d() {
  local it; it="$(resolve_best "${1:-}")"
  local ck="$CKPTS/$it.pt"
  echo "=== stage D: the same pair at four simulation budgets, both sides matched ==="
  echo "    400 is the ladder's budget; 3200 is what zero5 self-played at"
  for s in 400 800 1600 3200; do
    SIMS="$s" match "sims_${it}_vs_bar_s${s}" "$ck" --games "$(games 200)" \
      --opponent checkpoint --opponent-checkpoint "$BAR"
  done
  echo "=== stage D done ($it) ==="
}

case "${1:-a}" in
  a)   stage_a "${2:-6}" ;;
  b)   stage_b "${2:-}" ;;
  c)   stage_c "${2:-}" ;;
  d)   stage_d "${2:-}" ;;
  all) stage_a "${2:-6}"
       it="$(resolve_best)"
       echo; echo "### stage A's winner is $it -- running B, C, D against it"; echo
       stage_b "$it"; stage_c "$it"; stage_d "$it"
       echo; $PY -m nn.ladder --run "$RUN" ${FROM:+--from "$FROM"} ;;
  -h|--help) sed -n '2,60p' "$0" | sed 's/^# \?//' ;;
  *)   echo "usage: $0 a [jobs] | b|c|d [iterNNN] | all [jobs]"; exit 2 ;;
esac
