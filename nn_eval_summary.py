#!/usr/bin/env python3
"""Tabulate the zero4 evaluation matches. Reads $MINIZERO_DATA/experiments/zero4_eval/*.json."""
import glob, json, math, os, sys

OUT = os.path.expanduser("~/.local/share/minihouse-zero/experiments/zero4_eval")

def elo(s, n):
    f = 1.0 / (2 * n)
    s = min(max(s, f), 1 - f)
    return -400.0 * math.log10(1.0 / s - 1.0)

def elo_err(r):
    """Elo half-width of one standard error, linearised at the measured score."""
    s, e = r["score"], r["stderr"]
    if e == 0 or not (0 < s < 1):
        return 0.0
    return 400.0 / math.log(10) * e / (s * (1 - s))

def load(pat):
    out = []
    for p in sorted(glob.glob(os.path.join(OUT, pat))):
        with open(p) as fh:
            r = json.load(fh)
        r["_name"] = os.path.basename(p)[:-5]
        out.append(r)
    return out

def show(rows, title):
    if not rows:
        return
    print("\n%s" % title)
    print("  %-38s %5s %14s %8s %9s %9s %6s" %
          ("match", "games", "+w =d -l", "score", "Elo", "+/-", "ms x"))
    for r in rows:
        k = r["subject_ms_per_move"] / max(1e-9, r["opponent_ms_per_move"])
        print("  %-38s %5d %5d %4d %4d %8.3f %+9.1f %9.1f %6.2f" %
              (r["_name"], r["games"], r["wins"], r["draws"], r["losses"],
               r["score"], elo(r["score"], r["games"]), elo_err(r), k))

lad = load("ladder_*.json")
if lad:
    print("\nStage A -- zero4 checkpoint ladder vs zero3/iter046, 400 sims a side")
    print("  (run 6-way parallel: scores are sound, ms/move is contended -- ignore it)")
    print("  %-10s %8s %14s %9s %8s" % ("checkpoint", "score", "+w =d -l", "Elo", "+/-"))
    for r in lad:
        print("  %-10s %8.3f %5d %4d %4d %+9.1f %8.1f" %
              (r["_name"].replace("ladder_", ""), r["score"],
               r["wins"], r["draws"], r["losses"],
               elo(r["score"], r["games"]), elo_err(r)))
    best = max(lad, key=lambda r: r["score"])
    n = sum(r["games"] for r in lad)
    mean = sum(r["score"] * r["games"] for r in lad) / n
    print("  ---")
    print("  best      %s at %.3f;  ladder mean %.3f over %d games"
          % (best["_name"].replace("ladder_", ""), best["score"], mean, n))

show(load("best_*.json"), "Stage B -- decisive matches, run alone (clocks are honest)")
show(load("equaltime_*.json"), "Stage C -- equal time: incumbent given extra simulations")

for r in load("equaltime_*.json") + load("best_*.json"):
    k = r["subject_ms_per_move"] / max(1e-9, r["opponent_ms_per_move"])
    need = 70.0 * math.log2(k) if k > 0 else 0.0
    got = elo(r["score"], r["games"])
    print("  %-38s got %+7.1f  needs %+6.1f  margin %+7.1f"
          % (r["_name"], got, need, got - need))
