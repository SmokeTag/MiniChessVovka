#!/usr/bin/env python3
"""Measure the current weights against fixed references, and register the result.

    ./venv/bin/python -m nn.evaluate                       # run the battery, register it
    ./venv/bin/python -m nn.evaluate --checkpoint <path>   # ... a specific checkpoint
    ./venv/bin/python -m nn.evaluate --label "after 100h"  # ... with a note in the log
    ./venv/bin/python -m nn.evaluate --history             # what has been registered so far
    ./venv/bin/python -m nn.evaluate --quick --no-register # a look, not a record

**Nothing in the training loop imports this.** `nn/zero.py` runs unattended for hours and
should spend that time training; a measurement good enough to keep is worth minutes, not
seconds, and wants to be run deliberately -- after a training run, or whenever the
current point is worth writing down. `nn.arena` remains the tool for asking one question
about one pair of players; this is the fixed battery you re-run unchanged for months.

**The battery is pinned, and versioned.** Opponents, game counts, seed, opening range,
simulations and ply cap are the constants below, stamped into every row as
`battery_version`. That is the whole value of the file: two rows are comparable because
nothing about the measurement moved between them. Changing any constant means bumping
the version, and `--history` then refuses to draw the old rows and the new ones as one
series -- the same discipline `eval_version` enforces on the opening book.

**Rungs are not weighted equally, and cost is only half the reason.** A rung's games are
set by what it is *for*. Random and depth 2 are smoke tests -- they saturate early and
40/100 games is plenty to catch a regression. Depth 6 is the frontier: expensive at 11.4s
a game, and coarse on purpose, because placing the subject near a depth is a cruder
question than measuring how far it moved. The anchor and depth 4 are where a run's
progress actually shows, so they carry 400 and 300 games. The alternative -- scaling
every rung up together with `--games` -- spends almost all of the extra time on depth 6,
which is the rung that needs it least.

**A ladder, not one instrument.** A single opponent is only informative while the
subject is near it: depth-2 alpha-beta read 0/40 for the first nine iterations of run
zero1 while the network was improving fastest, because a floor tells you nothing about
how far below it you are. So the battery spans a range -- random, three alpha-beta
depths, and a fixed network anchor -- and the rung that carries the signal moves up as
the subject improves. Expect saturated rungs at both ends of any single run; they are
what makes the ladder work, not wasted games. A fourth alpha-beta depth (8) exists but
is opt-in via `--deep`: it costs enough per move that it should not be sunk into a
routine measurement, only asked for once the subject is plausibly near depth 6.

**The anchor is the tracked checkpoint, not "the previous best".** `weights/` holds
milestone networks in git precisely so a reference can be immune to a retrain, a cleaned
data directory or a lost machine. Measuring against your own latest best is how a plateau
disguises itself as progress.

**Simulations are fixed; time is recorded.** The project's bar is stated at equal time
control, but a wall clock is a property of this machine on this afternoon and would make
two rows incomparable for the wrong reason. So the registered budget is a simulation
count, and every row also carries ms/move for both sides -- which is what makes the
equal-time claim checkable after the fact rather than assumed.

**The battery never reads or writes `book.db`.** Every alpha-beta rung runs under
`use_book=False`, the same gate `nn/teacher.py` uses. Two reasons, and the first is the
serious one: a rung that consults the opening book is as strong as whatever book happens
to sit on this machine, which makes the measurement unreproducible in exactly the way
this file exists to prevent. The second is that a search left to its own devices also
*writes* what it finds, and the book is frozen at ply 12.

Registering is idempotent: a checkpoint is identified by the sha256 of its file, and
re-running the same battery on the same bytes reports the existing row instead of
appending a second one. `--force` overrides, `--label` distinguishes deliberate repeats.
"""
import argparse
import contextlib
import datetime
import hashlib
import io
import json
import math
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import minichess_engine as rs
from nn import paths

# ---------------------------------------------------------------------------
# The battery. Changing anything in this block means bumping BATTERY_VERSION.
# ---------------------------------------------------------------------------

BATTERY_VERSION = 4

SIMULATIONS = 400       # what self-play spends per move, so this is what a run's weights were shaped by
BATCH = 16              # virtual loss is worth ~8x here; above this the boundary, not the GPU, is the cost
PLY_CAP = 200
OPENING_PLIES = (2, 8)
OPENINGS_FILE = "bench/balanced_openings.json"
SEED = 20260902         # fixed: the same openings in the same order, every time
GAMES = 100             # per rung, halved by --quick
ANCHOR = "weights/v0.2-bootstrap-150k/best.pt"

RUNGS = (
    # A broken checkpoint, a sign-flipped value head or a scrambled action map shows up
    # here first and unmistakably, in seconds. It is a smoke test, not a measurement.
    {"key": "random", "kind": "random", "games_scale": 0.4},
    # The low rung. Saturates upward early -- a trained net with a tree beats it -- and
    # is kept because a regression is visible here before anywhere else.
    {"key": "alphabeta-d2", "kind": "alphabeta", "depth": 2, "games_scale": 1.0},
    # The working rung for anything past the bootstrap network, and in zero2 the only one
    # that moved over ten iterations -- so it gets the games to say so with a straight
    # face. Cheap enough (1.3s a game) that 300 costs six minutes.
    {"key": "alphabeta-d4", "kind": "alphabeta", "depth": 4, "games_scale": 3.0},
    # Costs roughly ten times depth 4 per move; scaled down rather than dropped, since a
    # run this long is expected to reach and pass it.
    {"key": "alphabeta-d6", "kind": "alphabeta", "depth": 6, "games_scale": 0.6},
    # The anchor: the milestone network tracked in git, at the same simulation budget.
    # This is the rung that answers "has self-play passed the teacher-trained net yet",
    # and being a fixed network it is also the only rung that tracks a run's *progress*
    # rather than its placement -- so it carries the most games of any of them. At 100 it
    # could not: zero2's iterations 8 and 18 read 0.630 and 0.640 here (+/-0.048) while a
    # 400-game head-to-head between those same two checkpoints measured 0.532 +/- 0.025.
    # It is also the cheapest informative rung, 1.6s a game against depth 6's 11.4s.
    {"key": "anchor-v0.2", "kind": "anchor", "path": ANCHOR, "games_scale": 4.0},
)

# Off by default: depth 8 costs enough per move (well past depth 6's already-steep
# jump) that it is not worth sinking into a routine measurement -- ask for it with
# --deep once the subject looks like it is closing on depth 6.
DEEP_RUNG = {"key": "alphabeta-d8", "kind": "alphabeta", "depth": 8, "games_scale": 0.3}

# ---------------------------------------------------------------------------

def history_path():
    return os.path.join(paths.subdir("evals"), "history.jsonl")

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def elo(score, games):
    """Elo difference implied by a score, with 0 and 1 clamped to the resolution limit.

    A clean sweep does not mean an infinite gap, it means the match was too short to
    measure one; clamping to half a game is the conventional way to say that.
    """
    if games <= 0:
        return 0.0
    floor = 1.0 / (2 * games)
    score = min(max(score, floor), 1.0 - floor)
    return -400.0 * math.log10(1.0 / score - 1.0)

def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=paths.repo_root(), capture_output=True, text=True, timeout=5)
        commit = out.stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"],
                               cwd=paths.repo_root(), capture_output=True, text=True, timeout=10)
        return (commit + "-dirty") if dirty.stdout.strip() else commit
    except Exception:
        return None

def resolve_checkpoint(args):
    if args.checkpoint:
        return os.path.abspath(os.path.expanduser(args.checkpoint))
    return os.path.join(paths.checkpoint_dir(args.run, create=False), "best.pt")

def load_net(path, device):
    from nn.model import load_checkpoint
    return load_checkpoint(path, device=device)

def build_opponent(rung, device, games):
    from nn import arena

    if rung["kind"] == "random":
        return arena.RandomPlayer(seed=SEED)
    if rung["kind"] == "alphabeta":
        return arena.AlphaBetaPlayer(rung["depth"])
    if rung["kind"] == "anchor":
        path = os.path.join(paths.repo_root(), rung["path"])
        if not os.path.exists(path):
            return None
        net, _ = load_net(path, device)
        return arena.MctsPlayer(net, device, simulations=SIMULATIONS, batch=BATCH,
                                name=rung["key"])
    raise ValueError("unknown rung kind %r" % rung["kind"])

@contextlib.contextmanager
def bookless():
    """Run the alpha-beta rungs with the opening book gated off, both ways.

    `use_book` gates the probe at the root of `find_best_move` and the store at the
    bottom of it, so this both keeps a local book out of the opponent's strength and
    keeps the battery's searches out of a book that is frozen at ply 12.
    """
    previous = rs.get_search_knobs()
    rs.set_search_knobs({"use_book": False})
    try:
        yield
    finally:
        rs.set_search_knobs({"use_book": previous.get("use_book", True)})

def run_battery(path, args):
    import torch
    from nn import arena

    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    with hushed(args.verbose):
        net, meta = load_net(path, device)
    subject = arena.MctsPlayer(net, device, simulations=SIMULATIONS, batch=BATCH,
                               name="subject@%d" % SIMULATIONS)

    digest = sha256_of(path)
    rungs = list(RUNGS) + ([DEEP_RUNG] if args.deep else [])
    scale = 0.5 if args.quick else 1.0

    print("subject   %s" % path)
    print("          run %s, epoch %s, top1 %s, sha %s"
          % (meta.get("run", "?"), meta.get("epoch", "?"),
             _fmt(meta.get("metrics", {}).get("top1")), digest[:12]))
    print("battery   v%d, %d sims, batch %d, seed %d, openings %s"
          % (BATTERY_VERSION, SIMULATIONS, BATCH, SEED, OPENINGS_FILE))
    print()

    results = []
    for rung in rungs:
        games = int(round((args.games or GAMES) * rung["games_scale"] * scale / 2)) * 2
        games = max(games, 2)

        with hushed(args.verbose):
            opponent = build_opponent(rung, device, games)
        if opponent is None:
            print("  %-14s skipped -- %s is missing" % (rung["key"], rung.get("path")))
            continue
        if rung["kind"] == "anchor" and sha256_of(
                os.path.join(paths.repo_root(), rung["path"])) == digest:
            print("  %-14s skipped -- the subject *is* the anchor" % rung["key"])
            continue

        print("  %-14s %d games ..." % (rung["key"], games), end=" ", flush=True)
        with hushed(args.verbose), bookless():
            op_path = os.path.join(paths.repo_root(), OPENINGS_FILE)
            row = arena.run_match(subject, opponent, games=games, seed=SEED,
                                  opening_plies=OPENING_PLIES, ply_cap=PLY_CAP, quiet=True,
                                  openings_file=op_path if os.path.exists(op_path) else None)
        row["rung"] = rung["key"]
        row["elo"] = elo(row["score"], row["games"])
        results.append(row)
        print("score %.3f ± %.3f   %+.0f Elo   %.0f/%.0f ms per move   (%.0fs)"
              % (row["score"], row["stderr"], row["elo"],
                 row["subject_ms_per_move"], row["opponent_ms_per_move"], row["seconds"]))

        if row["anomalies"]:
            print("      ANOMALIES: %s" % ", ".join(sorted(set(row["anomalies"]))[:3]))

    return {
        "registered": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "battery_version": BATTERY_VERSION,
        "label": args.label,
        "checkpoint": path,
        "sha256": digest,
        "run": meta.get("run"),
        "epoch": meta.get("epoch"),
        "top1": meta.get("metrics", {}).get("top1"),
        "value_scale": meta.get("value_scale"),
        "encoding": {"planes": rs.ENCODE_PLANES, "action_space": rs.ACTION_SPACE},
        "commit": git_commit(),
        "simulations": SIMULATIONS,
        "batch": BATCH,
        "seed": SEED,
        "device": device.type,
        "results": results,
    }

@contextlib.contextmanager
def hushed(verbose):
    """Swallow the engine's own chatter for the length of a match.

    Both layers narrate, to different places: `ai.find_best_move` prints "thinking with
    Rust engine" to stdout from Python, and `search.rs` writes its iterative-deepening
    lines with `eprintln!` to **stderr**. So neither a `redirect_stdout` nor a
    stdout-only fd swap is enough -- the extension never looks at `sys.stdout`, and half
    the noise is not on stdout at all. Both descriptors go to /dev/null for the length of
    a match.

    This does hide a genuine warning raised during a match. An exception is unaffected:
    it propagates as a Python object and prints after the descriptors are restored.
    --verbose gives the noise back when a match is misbehaving.
    """
    if verbose:
        yield
        return
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        os.close(saved[0])
        os.close(saved[1])
        os.close(devnull)

def _fmt(x, spec="%.3f"):
    return "?" if x is None else spec % x

def already_registered(digest, label):
    for row in read_history():
        if (row.get("sha256") == digest
                and row.get("battery_version") == BATTERY_VERSION
                and row.get("label") == label):
            return row
    return None

def read_history():
    path = history_path()
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return rows

def register(record):
    path = history_path()
    with open(path, "a") as fh:
        fh.write(json.dumps(record) + "\n")
    return path

def print_history(rows):
    if not rows:
        print("nothing registered yet -- run `python -m nn.evaluate`")
        return

    current = [r for r in rows if r.get("battery_version") == BATTERY_VERSION]
    stale = len(rows) - len(current)

    keys = []
    for row in current:
        for res in row.get("results", []):
            if res["rung"] not in keys:
                keys.append(res["rung"])

    head = "%-16s %-22s %5s" % ("when", "what", "top1")
    for key in keys:
        head += " %14s" % key
    print(head)
    print("-" * len(head))

    for row in current:
        when = (row.get("registered") or "")[:16].replace("T", " ")
        what = row.get("label") or "%s/%s" % (row.get("run") or "?", row.get("epoch"))
        line = "%-16s %-22s %5s" % (when, what[:22], _fmt(row.get("top1"), "%.3f"))
        scores = {r["rung"]: r for r in row.get("results", [])}
        for key in keys:
            res = scores.get(key)
            line += " %14s" % ("--" if res is None
                               else "%.3f %+5.0f" % (res["score"], res["elo"]))
        print(line)

    print()
    print("score, then Elo, against each rung. %d sims a move, battery v%d."
          % (SIMULATIONS, BATTERY_VERSION))
    if stale:
        print("%d row(s) from an earlier battery version are not shown: a different "
              "measurement is not the same series." % stale)

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default=None, help="default: the run's best.pt")
    ap.add_argument("--run", default="bootstrap", help="checkpoint run name")
    ap.add_argument("--label", default=None, help="a note stored with the row")
    ap.add_argument("--games", type=int, default=None,
                    help="games for a full-weight rung (default %d)" % GAMES)
    ap.add_argument("--quick", action="store_true", help="half the games; a look, not a record")
    ap.add_argument("--deep", action="store_true", help="add the depth-8 rung (very slow)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--verbose", action="store_true",
                    help="let the engine's own per-search chatter through")
    ap.add_argument("--no-register", action="store_true", help="run it, do not append")
    ap.add_argument("--force", action="store_true", help="append even if already registered")
    ap.add_argument("--history", action="store_true", help="print the log and exit")
    args = ap.parse_args()

    if args.history:
        print_history(read_history())
        return

    path = resolve_checkpoint(args)
    if not os.path.exists(path):
        raise SystemExit("no checkpoint at %s -- train one, or pass --checkpoint" % path)

    if not (args.no_register or args.force):
        seen = already_registered(sha256_of(path), args.label)
        if seen:
            print("these bytes are already registered against battery v%d (%s)."
                  % (BATTERY_VERSION, seen.get("registered")))
            print("re-run with --force to add another row, or --label to distinguish it.")
            print()
            print_history([seen])
            return

    record = run_battery(path, args)

    if args.no_register:
        print("\nnot registered (--no-register).")
        return
    print("\nregistered in %s" % register(record))

if __name__ == "__main__":
    main()
