#!/usr/bin/env python3
"""Read a run's per-iteration ladder: the trajectory, its slope, and where it is heading.

    ./venv/bin/python -m nn.ladder --run zero5          the table, the fits, the stages
    ./venv/bin/python -m nn.ladder --run zero5 --best   one bare iteration name, for scripts
    ./venv/bin/python -m nn.ladder --run zero5 --csv    the same rows, for a plot elsewhere

Reads what `eval_zero.sh` writes into
`$MINIZERO_DATA/experiments/<run>_eval/` and turns 40-odd JSON files into the three
things a ladder is for.

**One: which checkpoint is best.** Not the last one. The training-seed noise floor is
~+/-7 Elo (`docs/TUNING.md`), so the final iteration is not reliably the strongest, which
is exactly why the loop saves every checkpoint and gates on none of them.

**Two: is the run moving at all, and how fast.** A slope with a t-statistic, plus the
check that convicted zero4 -- the scatter of the ladder against the binomial noise floor
its game count implies. zero4's ladder scattered by sd 0.0171 where 400 games implies
0.0250: *less* variation than chance, meaning every apparent wiggle across 22 iterations
was measurement noise and the underlying series was flat. If a ladder's scatter does not
clear its own noise floor, no amount of staring at the shape will help.

**Three: when does it cross the bar.** The slope on the bar's rung extrapolated to a score
of 0.500. The bar is the network of the run's own size -- `z4` for a 128x10, `z3` for a
64x6, `--primary`, which `eval_zero.sh` passes from the run's NET. Read this as an order of magnitude and not a date, for a reason that is
structural rather than statistical: **a from-scratch learning curve is concave.** The
early iterations climb fastest, so a line fitted through all of them over-predicts. Two
fits are printed for that reason -- every point, and a tail window -- and the tail one is
the one to believe. If they disagree by a lot, the run is still in its steep phase and
neither is a forecast yet.

**Elo, not score, is what gets fitted.** Score is compressed near 0 and 1, so a straight
line through scores curves in Elo and a run's early iterations look slower than they were.

Nothing here imports torch or numpy -- it is a reader, and it should stay runnable on a
machine that has never installed either.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nn import paths

# The two network rungs, named for their opponent. Which one is the bar depends on the run:
# the one of its own size, since that one is equal time at the same --sims.
NETS = {"z3": ("zero3/iter046", "64x6"), "z4": ("zero4/iter024", "128x10")}


def rungs(primary):
    """The rungs stage A writes, in the order they should be read.

    Cheapest and most saturated first, so the eye travels up the ladder as the run does.
    The label says what the rung is for, because a bare "z3" does not.
    """
    (cross,) = [k for k in NETS if k != primary]
    return [
        ("d2", "alpha-beta d2", "floor-breaker; expected to saturate"),
        (cross, NETS[cross][0], "the other size, a %s -- needs the clock conversion"
         % NETS[cross][1]),
        ("d4", "alpha-beta d4", "outside the network family"),
        (primary, NETS[primary][0], "THE BAR -- same %s, so equal time by construction"
         % NETS[primary][1]),
    ]


def eval_dir(run, create=False):
    return paths.subdir("experiments", "%s_eval" % run, create=create)


def elo(score, games):
    """Elo implied by a score, with a clean sweep clamped to the match's resolution limit.

    Same function as `nn/evaluate.py`. 1.000 does not mean an infinite gap, it means the
    match was too short to measure one.
    """
    if games <= 0:
        return 0.0
    floor = 1.0 / (2 * games)
    score = min(max(score, floor), 1.0 - floor)
    return -400.0 * math.log10(1.0 / score - 1.0)


def elo_stderr(score, stderr, games):
    """Propagate the binomial standard error through the Elo curve.

    d(Elo)/d(score) = 400 / (ln(10) * score * (1 - score)), which blows up at the ends --
    correctly. A rung sitting at 0.95 cannot resolve anything, and the error bar should
    say so rather than quietly staying small.
    """
    if games <= 0 or stderr <= 0:
        return 0.0
    floor = 1.0 / (2 * games)
    s = min(max(score, floor), 1.0 - floor)
    return 400.0 / (math.log(10) * s * (1 - s)) * stderr


def load_ladder(run):
    """{rung: [(iteration, row)]}, sorted, from ladder_<rung>_iter<NNN>.json."""
    out = {}
    pattern = re.compile(r"ladder_([a-z0-9]+)_iter(\d+)\.json$")
    for path in sorted(glob.glob(os.path.join(eval_dir(run), "ladder_*.json"))):
        m = pattern.search(os.path.basename(path))
        if not m:
            continue
        try:
            row = json.load(open(path))
        except ValueError:
            continue
        out.setdefault(m.group(1), []).append((int(m.group(2)), row))
    for rung in out:
        out[rung].sort(key=lambda kv: kv[0])
    return out


def _natural(name):
    """Sort key that reads embedded integers as numbers.

    Stage D exists to be read down the column -- 400, 800, 1600, 3200 -- and plain string
    order puts s1600 ahead of s400, which inverts the one trend the stage is for.
    """
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def load_stage(run, prefix):
    rows = []
    for path in glob.glob(os.path.join(eval_dir(run), "%s_*.json" % prefix)):
        try:
            rows.append((os.path.basename(path)[:-5], json.load(open(path))))
        except ValueError:
            pass
    rows.sort(key=lambda kv: _natural(kv[0]))
    return rows


def checkpoint_iters(run):
    d = os.path.join(paths.data_root(), "zero", run, "checkpoints")
    return sorted(int(m.group(1)) for f in glob.glob(os.path.join(d, "iter[0-9]*.pt"))
                  for m in [re.search(r"iter(\d+)\.pt$", f)] if m)


def fit(points):
    """OLS of y on x. Returns (slope, se_slope, intercept, n, t) or None below 3 points.

    Unweighted: within one rung every point carries the same game count, so weighting
    would change nothing, and across rungs these are never mixed.
    """
    n = len(points)
    if n < 3:
        return None
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    if sxx == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in points)
    slope = sxy / sxx
    intercept = my - slope * mx
    sse = sum((y - (intercept + slope * x)) ** 2 for x, y in points)
    se = math.sqrt(sse / (n - 2) / sxx) if n > 2 and sse > 0 else 0.0
    return slope, se, intercept, n, (slope / se if se else float("inf"))


def stdev(values):
    n = len(values)
    if n < 2:
        return 0.0
    m = sum(values) / n
    return math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))


def print_table(ladder, primary, run="the subject"):
    table = rungs(primary)
    present = [(k, label, why) for k, label, why in table if k in ladder]
    extra = [(k, k, "") for k in sorted(ladder) if k not in dict((r[0], r) for r in table)]
    present += extra
    if not present:
        print("no ladder results yet -- run ./eval_zero.sh %s a" % run)
        return present

    iters = sorted({i for rung in ladder.values() for i, _ in rung})
    head = "%-5s" % "iter"
    for key, label, _ in present:
        head += " | %-18s" % label
    print(head)
    print("-" * len(head))

    by = {k: dict(v) for k, v in ladder.items()}
    for i in iters:
        line = "%-5d" % i
        for key, _, _ in present:
            row = by[key].get(i)
            if row is None:
                line += " | %-18s" % "--"
            else:
                line += " | %.3f %+5.0f %4dg" % (
                    row["score"], elo(row["score"], row["games"]), row["games"])
        print(line)
    print()
    print("score, Elo, games. Positive Elo means %s is ahead of that rung." % run)
    for key, label, why in present:
        if why:
            print("  %-4s %-16s %s" % (key, label, why))
    return present


def print_fits(ladder, present, tail, primary, start=None):
    print()
    print("=== is it moving? ===")
    for key, label, _ in present:
        rows = ladder.get(key) or []
        if len(rows) < 3:
            continue
        points = [(i, elo(r["score"], r["games"])) for i, r in rows]
        scores = [r["score"] for _, r in rows]
        games = rows[0][1]["games"]
        # The zero4 test: a ladder whose scatter is under its own binomial noise floor is
        # flat, whatever shape the points appear to trace.
        noise = math.sqrt(0.25 / games)
        got = stdev(scores)
        f = fit(points)
        if f is None:
            continue
        slope, se, _, n, t = f
        # Two independent questions, and only their conjunction is the zero4 verdict:
        # a trend indistinguishable from zero AND less spread than chance alone would
        # produce. Either one on its own is a hint. A rung can scatter under its floor
        # while still trending hard (a smooth climb has little residual scatter), so
        # flagging on the scatter alone would call a rising run flat.
        flat = got < noise and abs(t) < 2.0
        print("  %-4s %-16s %+6.2f +- %.2f Elo/iter  (t=%.2f, n=%d)   scatter %.4f vs "
              "noise floor %.4f  %s"
              % (key, label, slope, se, t, n, got, noise,
                 "FLAT -- no trend and less spread than chance" if flat
                 else ("(scatter under the floor, but the trend is real)" if got < noise
                       else "")))

    rows = ladder.get(primary) or []
    if len(rows) < 3:
        return
    points = [(i, elo(r["score"], r["games"])) for i, r in rows]
    # On a branch the tail that matters is the branch's own, not the last `tail` points:
    # a window straddling the branch point fits the parent's plateau into the answer.
    cut = start if start is not None else max(points[0][0], points[-1][0] - tail + 1)
    tail_points = [p for p in points if p[0] >= cut]

    print()
    print("=== when does it cross the bar? (rung %s, score 0.500) ===" % primary)
    for name, pts in (("all %d points" % len(points), points),
                      (("since branch, %d+" if start is not None else "tail, iter %d+") % cut,
                       tail_points)):
        f = fit(pts)
        if f is None:
            print("  %-20s too few points" % name)
            continue
        slope, se, intercept, n, t = f
        here = intercept + slope * points[-1][0]
        # A crossing date computed from a slope that is not distinguishable from zero is
        # not a weak forecast, it is an artefact of the noise: divide any small residual
        # trend into the distance remaining and you get a number. zero4's ladder is the
        # worked example -- flat by every other test, and its tail still "predicts"
        # parity in three iterations. Refuse to print one below |t| = 2.
        if abs(t) < 2.0:
            verdict = "no forecast -- slope is not distinguishable from zero"
        elif slope <= 0:
            verdict = "moving away from the bar"
        else:
            cross = -intercept / slope
            # "Already there" has to be a statement about the board, not about the line.
            # zero5's all-points fit put iter018 at +17 while it measured -49: a line
            # through a curve that climbed and then went flat sits above its recent points.
            measured = points[-1][1]
            if cross <= points[-1][0] and measured < 0:
                verdict = ("line misfits the data -- fitted %+.0f, measured %+.0f; ignore it"
                           % (here, measured))
            elif cross <= points[-1][0]:
                verdict = "already there"
            else:
                verdict = "iteration ~%.0f (%+.0f from here)" % (cross, cross - points[-1][0])
        print("  %-20s %+6.2f Elo/iter (t=%.2f), fitted now %+.0f Elo  ->  %s"
              % (name, slope, t, here, verdict))
    print()
    print("  A from-scratch curve is concave: the early iterations climb fastest, so the")
    print("  all-points fit over-predicts. Believe the tail. If the two disagree by a lot,")
    print("  the run is still in its steep phase and neither line is a forecast yet.")


def print_stage(run, prefix, title, note=None):
    rows = load_stage(run, prefix)
    if not rows:
        return
    print()
    print("=== %s ===" % title)
    for name, r in rows:
        ratio = r["subject_ms_per_move"] / max(1e-9, r["opponent_ms_per_move"])
        need = 70.0 * math.log2(ratio) if ratio > 0 else 0.0
        e = elo(r["score"], r["games"])
        se = elo_stderr(r["score"], r["stderr"], r["games"])
        print("  %-42s %.3f +- %.3f  %+6.0f +- %.0f Elo  %4dg  %.2fx clock"
              % (name[:42], r["score"], r["stderr"], e, se, r["games"], ratio))
        if abs(ratio - 1.0) > 0.10:
            print("      %s: needs %+.0f Elo to break even at equal time, margin %+.0f"
                  % ("costs more" if ratio > 1 else "costs less", need, e - need))
        if r.get("anomalies"):
            print("      !! %d anomalies: %s" % (len(r["anomalies"]), r["anomalies"][:2]))
    if note:
        print("  %s" % note)


def pick_best(run, ladder, primary, require_complete=True, start=None):
    """The highest-scoring checkpoint on the primary rung.

    Refuses on a partial ladder by default. Crowning a peak from whichever iterations
    happened to be measured is not a weaker version of this answer, it is a different
    and wrong one -- and stage B is expensive enough that it should not be spent on it.
    """
    rows = [(i, r) for i, r in (ladder.get(primary) or []) if start is None or i >= start]
    if not rows:
        return None, "no %s rung yet -- run stage A" % primary
    have = {i for i, _ in rows}
    want = {i for i in checkpoint_iters(run) if start is None or i >= start}
    missing = sorted(want - have)
    if require_complete and missing:
        return None, ("%d checkpoint(s) unmeasured on the %s rung: %s"
                      % (len(missing), primary,
                         ", ".join("iter%03d" % i for i in missing[:6])
                         + (" ..." if len(missing) > 6 else "")))
    best = max(rows, key=lambda kv: kv[1]["score"])
    return "iter%03d" % best[0], None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="zero5")
    ap.add_argument("--primary", choices=sorted(NETS), default="z4",
                    help="the bar's rung: the network of the run's size -- z4 (a 128x10, "
                         "the default) or z3 (a 64x6). eval_zero.sh passes it from NET")
    ap.add_argument("--tail", type=int, default=6,
                    help="iterations in the tail window for the forecast fit (default 6)")
    ap.add_argument("--best", action="store_true",
                    help="print one bare iteration name and exit; for eval_zero.sh")
    ap.add_argument("--from", dest="start", type=int, default=None,
                    help="a branch's first own iteration: --best picks only from here on, "
                         "and the forecast fits only these. The inherited rows still print")
    ap.add_argument("--any", action="store_true",
                    help="let --best answer from a partial ladder")
    ap.add_argument("--csv", action="store_true", help="rows for a plot, then exit")
    args = ap.parse_args()

    ladder = load_ladder(args.run)

    if args.best:
        name, why = pick_best(args.run, ladder, args.primary, require_complete=not args.any,
                              start=args.start)
        if name is None:
            print(why, file=sys.stderr)
            raise SystemExit(1)
        print(name)
        return

    if args.csv:
        print("iteration,rung,games,score,stderr,elo,subject_ms,opponent_ms")
        for key, rows in sorted(ladder.items()):
            for i, r in rows:
                print("%d,%s,%d,%.4f,%.4f,%.1f,%.1f,%.1f"
                      % (i, key, r["games"], r["score"], r["stderr"],
                         elo(r["score"], r["games"]),
                         r["subject_ms_per_move"], r["opponent_ms_per_move"]))
        return

    print("=== %s ladder (%s) ===" % (args.run, eval_dir(args.run)))
    print()
    present = print_table(ladder, args.primary, args.run)
    if present:
        print_fits(ladder, present, args.tail, args.primary, args.start)

    print_stage(args.run, "best", "stage B: decisive matches (run alone -- these clocks are honest)")
    print_stage(args.run, "equaltime", "stage C: equal time across the two network sizes",
                note="read the row whose clock ratio is nearest 1.00x; the others bracket it")
    print_stage(args.run, "sims", "stage D: the same pair at four simulation budgets",
                note="a score climbing with the budget means the 400-sim ladder under-reads this run")
    print_stage(args.run, "parent", "stage P: the branch against its parent at the same iteration",
                note="what the setting bought; about +25 before it counts (1000g +-11, seeds +-7)")

    name, why = pick_best(args.run, ladder, args.primary, require_complete=False,
                          start=args.start)
    print()
    if name:
        _, incomplete = pick_best(args.run, ladder, args.primary, require_complete=True,
                                  start=args.start)
        print("best on the %s rung: %s%s" % (args.primary, name,
                                             ("  (provisional -- %s)" % incomplete) if incomplete else ""))
    else:
        print(why)


if __name__ == "__main__":
    main()
