#!/usr/bin/env bash
# Measure a zero run's checkpoints: the per-iteration ladder, then the decisive matches.
#
# Every run goes without an evaluation gate, so every checkpoint it writes is unmeasured
# until this runs. Why the stages and rungs are what they are is in docs/TUNING.md
# ("Reading a run, iteration by iteration"); the short version is next to each stage below.
#
#   ./eval_zero.sh z5a all             A, then B/C/D on A's winner, then the ladder readout
#   ./eval_zero.sh z5a a               stage A: every checkpoint x 4 rungs, 6 at a time
#   ./eval_zero.sh z5a a 4             ... 4 at a time (leaves room for a running loop)
#   ./eval_zero.sh z5a b               stage B on the best checkpoint stage A found
#   ./eval_zero.sh z5a b iter024       ... on one you name instead
#   ./eval_zero.sh z5a c | d           stages C and D, same winner rule
#   ./eval_zero.sh z6a p               a branch against its parent at the same iteration
#   ./eval_zero.sh z5a ladder          read the trajectory: nn.ladder, branch-aware
#
#   MINIZERO_DATA=$(mktemp -d) ./eval_zero.sh zero5 all SCALE=0.02    1-min plumbing check
#
# Settings, as KEY=VALUE anywhere on the line:
#   SCALE   multiplies every game count. 0.02 runs the whole pipeline in about a minute and
#           proves the paths, the pool and the winner-picking; its scores mean nothing and
#           it writes where a real run would, so point MINIZERO_DATA at scratch for it.
#   SIMS    the ladder's simulation budget (400). Every measurement in the project was taken
#           at 400, so a trajectory at another budget cannot be laid beside the others.
#   BATCH   arena leaf batch (16)
#   OPENINGS opening suite: balanced (default, uses bench/balanced_openings.json via nn.arena),
#           random (legacy unfiltered walks), or a path to a JSON suite.
#   FROM    first iteration to measure; START  what "own start" means in stage B.
#           Both come from the run's BRANCH in zero_runs.conf: a branch is measured only
#           from its first own iteration, against the checkpoint it branched from.
#
# The bar follows the run's NET: the network of its own size, so a match against it at the
# same --sims is equal time by construction -- zero3/iter046 for a 64x6, zero4/iter024 for
# anything else. The other size needs stage C for an equal-time claim.
#
# Results: $MINIZERO_DATA/experiments/<run>_eval/*.json, one per match, plus a .log.
# Resumable at match granularity -- a match whose JSON exists is skipped, so re-running
# stage A after more iterations only measures the new ones. No match touches book.db:
# `nn.arena` sets use_book=False before it builds a player.
set -uo pipefail
cd "$(dirname "$0")"
source ./zero_runs.conf

case "${1:-}" in
  ""|-h|--help) sed -n '2,37p' "$0" | sed 's/^# \?//'; exit 0 ;;
esac
RUN="$1"; shift
zero_load "$RUN" || exit 2
SELFPLAY_SIMS="$SIMS"

DATA="${MINIZERO_DATA:-$HOME/.local/share/minihouse-zero}"
Z="$DATA/zero"
OUT="$DATA/experiments/${RUN}_eval"
CKPTS="$Z/$RUN/checkpoints"
PY="./venv/bin/python"

SIMS=400 BATCH=16 SCALE=1 OPENINGS=balanced
V04="weights/v0.4-selfplay-beats-d6/best.pt"
# The two network rungs and which is the bar. Rungs are named for their opponent (z3, z4)
# whatever their role, and the TAGs name stage B's files, so a 128x10 run's files keep the
# names they had before a 64x6 could be the subject.
Z3="$Z/zero3/checkpoints/iter046.pt" Z4="$Z/zero4/checkpoints/iter024.pt"
if [ "$NET" = 64x6 ]; then
  BAR="$Z3" BAR_RUNG=z3 BAR_TAG=zero3iter046 CROSS="$Z4" CROSS_RUNG=z4 CROSS_TAG=zero4iter024
else
  BAR="$Z4" BAR_RUNG=z4 BAR_TAG=zero4iter024 CROSS="$Z3" CROSS_RUNG=z3 CROSS_TAG=record_zero3iter046
fi
if [ -n "$BRANCH" ]; then
  AT="$((10#${BRANCH#*:}))"
  FROM="$((AT + 1))" START="$Z/${BRANCH%%:*}/checkpoints/iter$(printf %03d "$AT").pt"
else
  FROM="" START="$CKPTS/iter000.pt"
fi

POS=()
for a in "$@"; do
  case "$a" in
    SCALE=*|SIMS=*|BATCH=*|FROM=*|START=*|OPENINGS=*) printf -v "${a%%=*}" '%s' "${a#*=}" ;;
    *=*) echo "unknown setting '${a%%=*}' (see --help)" >&2; exit 2 ;;
    *)   POS+=("$a") ;;
  esac
done
STAGE="${POS[0]:-a}" ARG="${POS[1]:-}"

[ -d "$CKPTS" ] || { echo "no checkpoints at $CKPTS" >&2; exit 1; }
mkdir -p "$OUT"

# --- one match -------------------------------------------------------------------------
games() {  # game count, scaled, kept even -- every opening is played with both colours
  awk -v n="$1" -v s="$SCALE" 'BEGIN{ g=int(n*s/2)*2; print (g<2?2:g) }'
}

# match <name> <subject-checkpoint> <arena args...>
match() {
  local name="$1" ck="$2"; shift 2
  if [ -s "$OUT/$name.json" ]; then echo "  skip $name (done)"; return 0; fi
  if [ ! -s "$ck" ]; then echo "  skip $name (no $ck)"; return 0; fi
  local op_args=()
  case "$OPENINGS" in
    balanced|"") ;;
    random) op_args=(--random-openings) ;;
    *)      op_args=(--openings-file "$OPENINGS") ;;
  esac
  $PY -m nn.arena --sims "$SIMS" --batch "$BATCH" --checkpoint "$ck" \
      "${op_args[@]}" --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1 \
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

ladder() { $PY -m nn.ladder --run "$RUN" --primary "$BAR_RUNG" ${FROM:+--from "$FROM"} "$@"; }

# --- stage A: the trajectory ------------------------------------------------------------
# Four rungs, because a from-scratch run outgrows any single opponent: d2 carries the first
# iterations, the bar the last, and each is expected to be uninformative at the other end.
#
#   bar    400g  the network of the run's size -- z4 for a 128x10, z3 for a 64x6. Clock-matched
#                at the same --sims, so this score IS the equal-time answer, and it is the
#                rung whose slope gets extrapolated.
#   d4     300g  alpha-beta depth 4, ~1.0x a 128x10's clock at 400 sims: a rung outside the
#                network family, so a blind spot the nets share cannot hide.
#   cross  200g  the other size, for continuity with the zero3/zero4 series. Its clock is not
#                matched, so read it as a position in that series; stage C is the exact answer.
#   d2     200g  the floor-breaker for the first iterations; expected to saturate.
#
# Run in PARALLEL, so the ms/move readings here are contended and are not equal-time
# claims. Only the scores are read; stage B re-measures the winner alone.
stage_a() {
  local jobs="${1:-6}" n=0
  echo "=== stage A: ladder over $RUN's checkpoints${FROM:+ from iter$(printf %03d "$FROM")}, $jobs at a time, $SIMS sims ==="
  for it in $(iters); do
    local ck="$CKPTS/$it.pt"
    [ -n "$FROM" ] && [ "$((10#${it#iter}))" -lt "$FROM" ] && continue
    for spec in \
        "$BAR_RUNG:400:--opponent checkpoint --opponent-checkpoint $BAR" \
        "d4:300:--opponent alphabeta --depth 4" \
        "$CROSS_RUNG:200:--opponent checkpoint --opponent-checkpoint $CROSS" \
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
  echo "=== stage A done: $n matches run. Read it with: ./eval_zero.sh $RUN ladder ==="
}

# --- picking the winner -----------------------------------------------------------------
# The best checkpoint on the bar's rung. `nn.ladder --best` refuses if stage A has not covered
# every checkpoint -- a peak picked from a partial ladder is whichever iteration got measured.
resolve_best() {
  local it="${1:-}"
  [ -n "$it" ] || it="$(ladder --best 2>/dev/null)"
  [ -n "$it" ] || { echo "no winner: run stage A first, or name a checkpoint" >&2; exit 1; }
  [ -s "$CKPTS/$it.pt" ] || { echo "no checkpoint $CKPTS/$it.pt" >&2; exit 1; }
  echo "$it"
}

# --- stage B: the decisive matches -------------------------------------------------------
# Run alone and serially, so these clocks are the ones to quote. `vs_own_start` is what the
# run (or the branch) bought -- iter024-vs-iter003 is how zero4 was convicted of gaining nothing.
stage_b() {
  local it; it="$(resolve_best "${1:-}")" || exit 1
  local ck="$CKPTS/$it.pt"
  echo "=== stage B: decisive matches for $it, run alone (clocks here are honest) ==="
  match "best_${it}_vs_bar_${BAR_TAG}" "$ck" --games "$(games 1000)" \
    --opponent checkpoint --opponent-checkpoint "$BAR"
  match "best_${it}_vs_${CROSS_TAG}" "$ck" --games "$(games 1000)" \
    --opponent checkpoint --opponent-checkpoint "$CROSS"
  match "best_${it}_vs_v04" "$ck" --games "$(games 600)" \
    --opponent checkpoint --opponent-checkpoint "$V04"
  match "best_${it}_vs_own_start" "$ck" --games "$(games 1000)" \
    --opponent checkpoint --opponent-checkpoint "$START"
  match "best_${it}_vs_d4" "$ck" --games "$(games 400)" --opponent alphabeta --depth 4
  match "best_${it}_vs_d6" "$ck" --games "$(games 200)" --opponent alphabeta --depth 6
  echo "=== stage B done ($it) ==="
}

# --- stage C: equal time across the two network sizes -------------------------------------
# A 64x6 is ~1.45x cheaper a move than a 128x10, so a same-sims score flatters the bigger
# net by ~37 Elo on the 70*log2(K) rule. zero4 learned not to trust that arithmetic
# (predicted -37, measured -54), so buy the clock match instead: the 64x6 side gets the
# extra simulations -- the opponent when the run is a 128x10, the run itself when a 64x6.
stage_c() {
  local it; it="$(resolve_best "${1:-}")" || exit 1
  local ck="$CKPTS/$it.pt" base="$SIMS"
  if [ "$NET" = 64x6 ]; then
    # A 128x10 at 400 costs about a 64x6 at ~580: 600 is the match, 500 pays the run less.
    echo "=== stage C: equal time vs zero4/iter024 -- $RUN's 64x6 given more simulations ==="
    for s in 500 600; do
      SIMS="$s" match "equaltime_${it}_vs_zero4iter024_sub${s}" "$ck" --games "$(games 600)" \
        --opponent checkpoint --opponent-checkpoint "$CROSS" --opponent-sims "$base"
    done
  else
    echo "=== stage C: equal time vs zero3/iter046 -- the 64x6 given more simulations ==="
    for s in 600 800; do
      match "equaltime_${it}_vs_record_opp${s}" "$ck" --games "$(games 600)" \
        --opponent checkpoint --opponent-checkpoint "$CROSS" --opponent-sims "$s"
    done
  fi
  echo "    read the row whose measured ms ratio is nearest 1.00x; the others bracket it"
  echo "=== stage C done ($it) ==="
}

# --- stage D: was the ladder's budget the wrong lens? -------------------------------------
# The ladder plays at 400 sims whatever the run self-played at. Both sides get the same
# budget in each row, so what moves across them is whether this policy is shaped for a
# deeper tree than the ladder gives it. Climbs -> stage A under-reads the run. Flat -> the
# ladder is sound. 200 games a row: +/- 0.035, enough for a trend, not to call one row.
stage_d() {
  local it; it="$(resolve_best "${1:-}")" || exit 1
  local ck="$CKPTS/$it.pt"
  echo "=== stage D: the same pair at four simulation budgets, both sides matched ==="
  echo "    400 is the ladder's budget; $RUN self-played at $SELFPLAY_SIMS"
  for s in 400 800 1600 3200; do
    SIMS="$s" match "sims_${it}_vs_bar_s${s}" "$ck" --games "$(games 200)" \
      --opponent checkpoint --opponent-checkpoint "$BAR"
  done
  echo "=== stage D done ($it) ==="
}

# --- stage P: a branch against its parent, iteration for iteration --------------------------
# What a setting bought is the branch against the parent's own continuation, not against the
# checkpoint it branched from: the parent keeps moving (zero6 stepped ~+20 Elo at iter055
# with nothing changed), and `vs_own_start` credits the setting with that too. Same number
# of iterations on both sides, only the setting differs. The last iteration both have,
# unless one is named; 1000 games, run alone.
stage_p() {
  [ -n "$BRANCH" ] || { echo "stage p is for a branch -- $RUN has no BRANCH" >&2; exit 1; }
  local parent="${BRANCH%%:*}" it="${1:-}" c
  if [ -z "$it" ]; then
    for c in $(iters | sort -r); do
      [ "$((10#${c#iter}))" -ge "$FROM" ] && [ -s "$Z/$parent/checkpoints/$c.pt" ] && { it="$c"; break; }
    done
  fi
  [ -n "$it" ] || { echo "no own iteration of $RUN that $parent also has" >&2; exit 1; }
  [ -s "$Z/$parent/checkpoints/$it.pt" ] || { echo "$parent has no $it" >&2; exit 1; }
  echo "=== stage P: $RUN/$it vs $parent/$it -- same iterations, only the setting differs ==="
  match "parent_${it}_vs_${parent}_${it}" "$CKPTS/$it.pt" --games "$(games 1000)" \
    --opponent checkpoint --opponent-checkpoint "$Z/$parent/checkpoints/$it.pt"
  echo "=== stage P done ($it) ==="
}

case "$STAGE" in
  a)      stage_a "${ARG:-6}" ;;
  b)      stage_b "$ARG" ;;
  c)      stage_c "$ARG" ;;
  d)      stage_d "$ARG" ;;
  p)      stage_p "$ARG" ;;
  ladder) ladder ;;
  all)    stage_a "${ARG:-6}"
          it="$(resolve_best)" || exit 1
          echo; echo "### stage A's winner is $it -- running B, C, D against it"; echo
          stage_b "$it"; stage_c "$it"; stage_d "$it"
          [ -n "$BRANCH" ] && stage_p
          echo; ladder ;;
  *)      echo "unknown stage '$STAGE' -- a [jobs] | b|c|d|p [iterNNN] | all [jobs] | ladder" >&2; exit 2 ;;
esac
