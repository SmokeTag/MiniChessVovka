#!/usr/bin/env python3
"""Play the network against a reference opponent and report a score.

    ./venv/bin/python -m nn.arena --opponent random --games 200
    ./venv/bin/python -m nn.arena --opponent alphabeta --depth 2 --games 200
    ./venv/bin/python -m nn.arena --opponent alphabeta --depth 6 --games 200 --run bootstrap

This is the phase-2 exit criterion and, later, the gate every checkpoint has to pass.
The success bar for the whole project is stated against this harness and not against a
previous checkpoint: **beat the alpha-beta engine**. Measuring only against your own
past best is how a plateau disguises itself as progress.

The network here plays with **no search at all** -- one forward pass, mask the illegal
actions, take the argmax. That is deliberate for phase 2: it isolates whether the
encoding and the policy head learned anything, with no tree to cover for them. Phase 3
puts MCTS on top.

Pairing. Openings are random legal walks of a few plies, and **every opening is played
twice, once with each colour**. Both players are deterministic, so without an opening
book every game would be the same game; without the colour swap the result would
measure the opening's bias as much as the players'. The reported score is over all
games, wins + half draws, with a binomial standard error.
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ai
import minichess_engine as rs
from gamestate import GameState
from nn import paths

WIN, DRAW, LOSS = "win", "draw", "loss"
DEFAULT_SEED = 20260902
DEFAULT_OPENINGS_FILE = os.path.join(paths.repo_root(), "bench", "balanced_openings.json")

class RandomPlayer:
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def move(self, gs, legal):
        return self.rng.choice(legal)

class AlphaBetaPlayer:
    def __init__(self, depth):
        self.depth = depth
        self.name = "alphabeta-d%d" % depth

    def move(self, gs, legal):
        move = ai.find_best_move(gs, depth=self.depth)
        return move if move in legal else None

class PolicyPlayer:
    """Raw policy argmax over the legal actions. No search, no temperature."""

    def __init__(self, net, device, name="policy"):
        import torch
        self.torch = torch
        self.net = net.eval()
        self.device = device
        self.name = name

    def move(self, gs, legal):
        from nn import features
        torch = self.torch

        synced = ai._sync_to_rust(gs)
        x = torch.from_numpy(features.encode(synced)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits, _ = self.net(x)
        logits = logits.float().squeeze(0)

        indices = rs.legal_action_indices(synced)
        if not indices:
            return None
        best = max(indices, key=lambda i: logits[i].item())
        move = rs.action_index_to_move(synced, best)
        move = ai._normalize_promotion(move, gs.current_turn)
        return move if move in legal else None

class ValueLookaheadPlayer:
    """One ply of search: play the move whose resulting position the value head likes
    least *for the opponent*, resolving terminals exactly rather than evaluating them.

    **This is not the phase-2 exit criterion**, which is raw policy argmax. It exists to
    separate two explanations of a bad arena result: a network that has learnt nothing,
    versus a network that has learnt plenty and is being destroyed by having no tree. A
    searchless policy cannot see a stalemate coming or a mate available, and in a variant
    this tactical that is most of the gap. If one ply moves the number a long way, the
    representation and the heads are sound and phase 3 is the fix.
    """

    def __init__(self, net, device, name="value-1ply"):
        import torch
        self.torch = torch
        self.net = net.eval()
        self.device = device
        self.name = name

    def move(self, gs, legal):
        import numpy as np
        from nn import features
        torch = self.torch

        parent = ai._sync_to_rust(gs)
        mover = parent.current_turn
        planes, settled = [], []

        for m in legal:
            parent.make_ai_move(m)
            replies = parent.get_all_legal_moves()
            if not replies:
                # No reply: mate if the opponent is in check, otherwise stalemate.
                settled.append(1.0 if parent.is_in_check(parent.current_turn) else 0.0)
            elif parent.is_terminal_draw():
                settled.append(0.0)
            else:
                settled.append(None)
            planes.append(features.encode(parent))
            parent.undo_ai_move()

        x = torch.from_numpy(np.stack(planes)).to(self.device)
        with torch.inference_mode():
            _, child_value = self.net(x)
        child_value = child_value.float().cpu().numpy()

        # The child's value is in the *opponent's* frame; negate it into ours.
        scores = [s if s is not None else -float(v) for s, v in zip(settled, child_value)]
        best = max(range(len(legal)), key=lambda i: scores[i])
        assert mover == gs.current_turn
        return legal[best]

class MctsPlayer:
    """The network with a tree on top: PUCT, `simulations` per move, argmax on visits.

    This is what phase 3 exists to produce, and the difference from `PolicyPlayer` is
    the whole point of the phase -- the same weights, asked the same question, with a
    search between them and the board.

    The tree is carried across the moves of a game (`nn.mcts.Searcher`), so the root
    starts each move with the subtree under the move played already visited. Read a
    result with that in mind: `simulations` is what each move newly spends, not what its
    root ends up standing at, and the wall clock `timed_move` charges is the honest
    comparison against a fixed-depth opponent.
    """

    def __init__(self, net, device, simulations=800, batch=16, c_puct=None,
                 name=None, reuse=True, fpu=None, fpu_reduction=None,
                 use_solver=None, use_eval_cache=None, amp=False):
        from nn import mcts as mcts_mod
        self.evaluator = mcts_mod.Evaluator(net, device, amp=amp)
        self.simulations = simulations
        self.name = name or "mcts-%d" % simulations
        self.searcher = mcts_mod.Searcher(
            self.evaluator, simulations=simulations, batch=batch,
            c_puct=c_puct or mcts_mod.DEFAULT_C_PUCT, reuse=reuse,
            fpu=fpu, fpu_reduction=fpu_reduction,
            use_solver=use_solver, use_eval_cache=use_eval_cache)

    def new_game(self):
        self.searcher.reset()

    def move(self, gs, legal):
        tree = self.searcher.search(ai._sync_to_rust(gs))
        move = tree.best_move()
        if move is None:
            return None
        move = ai._normalize_promotion(move, gs.current_turn)
        return move if move in legal else None

def _quiet_depth_eval(rs_gs, depth=2):
    """White-relative alpha-beta score in cp, suppressing Rust search stderr."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    old2 = os.dup(2)
    os.dup2(devnull, 2)
    try:
        _, score = rs.find_best_move_with_score(rs_gs, depth=depth)
    finally:
        os.dup2(old2, 2)
        os.close(old2)
        os.close(devnull)
    return float(score)

def random_opening(rng, plies, max_eval=0, eval_depth=2):
    """A short legal walk whose end position is playable by both sides.

    When `max_eval > 0`, rejects walks whose `eval_depth`-ply alpha-beta score exceeds
    `max_eval` centipawns in magnitude, filtering out pre-decided openings that otherwise
    compress paired Elo differences toward 0.500.
    """
    tries = 200 if max_eval > 0 else 50
    for _ in range(tries):
        gs = GameState()
        gs.setup_initial_board()
        moves = []
        ok = True
        for _ in range(plies):
            legal = gs.get_all_legal_moves()
            if not legal:
                ok = False
                break
            move = rng.choice(legal)
            if not gs.make_move(move, False):
                ok = False
                break
            if gs.needs_promotion_choice:
                piece = rng.choice(["R", "N", "B"])
                gs.complete_promotion(piece if gs.current_turn == "b" else piece.lower())
                move = (move[0], move[1], piece if gs.current_turn == "w" else piece.lower())
            moves.append(move)
            gs.check_game_over()
            if gs.checkmate or gs.stalemate or gs.is_draw:
                ok = False
                break
        if ok and len(gs.get_all_legal_moves()) >= 2:
            if max_eval > 0:
                if abs(_quiet_depth_eval(ai._sync_to_rust(gs), depth=eval_depth)) > max_eval:
                    continue
            return moves
    raise RuntimeError("could not build an opening of %d plies" % plies)

def timed_move(player, gs, legal):
    """Ask a player for a move and charge it the wall time.

    The project's success bar is beating the alpha-beta engine **at equal time control**,
    but a phase gate is stated in simulations against a depth. Those are different
    claims, and a result at "800 sims vs depth 6" means very little without knowing which
    side was being given more thinking time. So every match reports both.
    """
    started = time.perf_counter()
    move = player.move(gs, legal)
    player.seconds = getattr(player, "seconds", 0.0) + (time.perf_counter() - started)
    player.moves = getattr(player, "moves", 0) + 1
    return move

def play_game(white, black, opening, ply_cap=200):
    """Returns (result_for_white, plies, reason). Illegal choices forfeit, loudly."""
    for p in (white, black):
        # A player that carries a tree between moves must not carry one between games.
        # Reuse is keyed on the position and would rebuild anyway; this is about not
        # holding a finished game's nodes for the length of a match.
        getattr(p, "new_game", lambda: None)()

    gs = GameState()
    gs.setup_initial_board()
    gs.ply_limit = ply_cap

    for move in opening:
        gs.make_move(move, False)
        if gs.needs_promotion_choice:
            gs.complete_promotion("R" if gs.current_turn == "w" else "r")
        gs.check_game_over()

    while True:
        if gs.check_game_over():
            break
        legal = gs.get_all_legal_moves()
        if not legal:
            break

        player = white if gs.current_turn == "w" else black
        move = timed_move(player, gs, legal)
        if move is None:
            # A masked argmax cannot pick an illegal action, so this is a real bug in
            # the move/index map, not a weak player. Never silently substitute.
            return (LOSS if gs.current_turn == "w" else WIN), gs.ply_count, \
                   "illegal move by %s" % player.name
        if not gs.make_move(move, False):
            return (LOSS if gs.current_turn == "w" else WIN), gs.ply_count, \
                   "rejected move by %s" % player.name
        if gs.needs_promotion_choice:
            gs.complete_promotion("R" if gs.current_turn == "w" else "r")

    if gs.checkmate:
        # check_game_over sets checkmate for the side *to move*, which has lost.
        return (LOSS if gs.current_turn == "w" else WIN), gs.ply_count, gs.game_over_message
    return DRAW, gs.ply_count, gs.game_over_message or "no legal moves"

def _deserialize_move(raw):
    if raw[0] == "drop":
        return ("drop", raw[1], (int(raw[2][0]), int(raw[2][1])))
    return ((int(raw[0][0]), int(raw[0][1])), (int(raw[1][0]), int(raw[1][1])), raw[2])

def load_openings_file(path):
    """Load pre-generated openings from JSON (created by `bench/gen_balanced_openings.py`)."""
    with open(path) as fh:
        data = json.load(fh)
    rows = data["openings"] if isinstance(data, dict) else data
    return [[_deserialize_move(m) for m in row["moves"]] for row in rows]

def run_match(subject, opponent, games, seed, opening_plies, ply_cap, quiet=True,
              max_opening_eval=0, opening_eval_depth=2, openings_file=None,
              random_openings=False):
    need = games // 2
    source = "random"
    use_file = openings_file
    explicit = bool(openings_file)
    if not use_file and not random_openings and max_opening_eval == 0 and os.path.exists(DEFAULT_OPENINGS_FILE):
        use_file = DEFAULT_OPENINGS_FILE

    openings = None
    if use_file:
        pool = load_openings_file(use_file)
        if len(pool) >= need:
            openings = pool[:need] if seed == DEFAULT_SEED else random.Random(seed).sample(pool, need)
            source = os.path.relpath(use_file, paths.repo_root())
        elif explicit:
            raise ValueError("%s has %d openings, need %d for %d games"
                             % (use_file, len(pool), need, games))

    if openings is None:
        eff_max = max_opening_eval if (random_openings or max_opening_eval > 0) else 250
        rng = random.Random(seed)
        openings = [
            random_opening(rng, rng.randint(*opening_plies),
                           max_eval=eff_max, eval_depth=opening_eval_depth)
            for _ in range(need)
        ]
        source = "random" if eff_max == 0 else "random(d%d<=%dcp)" % (opening_eval_depth, eff_max)

    tally = {WIN: 0, DRAW: 0, LOSS: 0}
    plies = []
    anomalies = []
    reasons = {}
    for p in (subject, opponent):
        p.seconds, p.moves = 0.0, 0
    started = time.time()

    for i, opening in enumerate(openings):
        for subject_is_white in (True, False):
            white, black = ((subject, opponent) if subject_is_white
                            else (opponent, subject))
            result, n, reason = play_game(white, black, opening, ply_cap)
            if not subject_is_white:
                result = {WIN: LOSS, LOSS: WIN, DRAW: DRAW}[result]
            tally[result] += 1
            plies.append(n)
            if result == DRAW:
                # How a draw happened is the whole diagnosis. A searchless policy cannot
                # see a stalemate coming or a repetition arriving, so a won game thrown
                # away that way is a conversion failure, not a strength failure -- and
                # it is exactly what a tree on top is expected to fix.
                reasons[reason] = reasons.get(reason, 0) + 1
            if "illegal" in reason or "rejected" in reason:
                anomalies.append(reason)

        if not quiet and (i + 1) % 10 == 0:
            done = (i + 1) * 2
            print("  %4d/%4d games  score %.3f  (%.0fs)"
                  % (done, games, score_of(tally), time.time() - started), flush=True)

    return {
        "subject": subject.name,
        "opponent": opponent.name,
        "games": sum(tally.values()),
        "wins": tally[WIN], "draws": tally[DRAW], "losses": tally[LOSS],
        "score": score_of(tally),
        "stderr": stderr_of(tally),
        "mean_plies": sum(plies) / len(plies) if plies else 0.0,
        "draw_reasons": reasons,
        "subject_ms_per_move": 1000.0 * subject.seconds / max(1, subject.moves),
        "opponent_ms_per_move": 1000.0 * opponent.seconds / max(1, opponent.moves),
        "subject_seconds": subject.seconds,
        "opponent_seconds": opponent.seconds,
        "anomalies": anomalies,
        "openings_source": source,
        "seconds": time.time() - started,
    }

def score_of(tally):
    n = sum(tally.values())
    return (tally[WIN] + 0.5 * tally[DRAW]) / n if n else 0.0

def stderr_of(tally):
    n = sum(tally.values())
    if n < 2:
        return 0.0
    p = score_of(tally)
    return (p * (1 - p) / n) ** 0.5

def _device(args):
    import torch
    return torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")


def build_net_player(path, args, device, tag, sims=None, legacy_mcts=False):
    """A network player from a checkpoint, configured from `args`.

    Both sides of a net-vs-net match come through here, which is why it takes the whole
    `args` rather than its own knobs: comparing two sets of *weights* only means anything
    at one budget, so by default the opponent mirrors the subject's simulations, batch,
    c_puct and reuse policy by construction rather than by the caller remembering to.

    `sims` overrides that one field, which is what asks the other question: the same
    weights at two budgets. A search that gains little from four times the simulations
    has saturated, and the self-play targets it writes are as good as they are going to
    get -- which is not something the ladder or a loss curve can tell you.

    The name carries the checkpoint's basename and the budget, as `PolicyPlayer` and
    `ValueLookaheadPlayer` already carried the basename -- with two networks in one match,
    "mcts-400 vs mcts-400" names neither of them, and with one network at two budgets the
    basename alone does not either.
    """
    from nn.model import load_checkpoint

    if not os.path.exists(path):
        raise SystemExit("no checkpoint at %s" % path)
    sims = args.sims if sims is None else sims
    net, meta = load_checkpoint(path, device=device)
    print("%s: %s (epoch %s, val top1 %.4f)"
          % (tag, path, meta.get("epoch"), meta.get("metrics", {}).get("top1", float("nan"))))
    base = os.path.basename(path)
    if sims:
        if legacy_mcts:
            fpu, fpu_red, solver, ecache = 0.0, None, False, False
            suffix = "-legacy"
        else:
            fpu = args.fpu
            fpu_red = args.fpu_reduction
            solver = False if args.no_solver else None
            ecache = False if args.no_eval_cache else None
            suffix = ""
        return MctsPlayer(net, device, simulations=sims, batch=args.batch,
                          c_puct=args.c_puct, reuse=not args.no_reuse,
                          fpu=fpu, fpu_reduction=fpu_red,
                          use_solver=solver, use_eval_cache=ecache,
                          amp=args.amp,
                          name="mcts%d%s@%s" % (sims, suffix, base))
    if args.lookahead:
        return ValueLookaheadPlayer(net, device, name="value1ply@%s" % base)
    return PolicyPlayer(net, device, name="policy@%s" % base)


def build_subject(args):
    path = args.checkpoint or os.path.join(paths.checkpoint_dir(args.run, create=False), "best.pt")
    if not args.checkpoint and not os.path.exists(path):
        raise SystemExit("no checkpoint at %s -- run nn.train first" % path)
    return build_net_player(path, args, _device(args), "subject", legacy_mcts=args.legacy_mcts)

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--opponent", choices=["random", "alphabeta", "checkpoint"],
                    default="random")
    ap.add_argument("--depth", type=int, default=2, help="alpha-beta opponent depth")
    ap.add_argument("--opponent-checkpoint", default=None,
                    help="opponent weights for --opponent checkpoint. Plays under the "
                         "subject's --batch/--c-puct, and its --sims unless "
                         "--opponent-sims says otherwise")
    ap.add_argument("--opponent-sims", type=int, default=None,
                    help="give the opponent a different simulation budget. Point it at "
                         "the subject's own checkpoint to measure what search is worth: "
                         "the same weights at 400 against 1600")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--openings-file", default=None,
                    help="opening suite JSON (defaults to bench/balanced_openings.json when present)")
    ap.add_argument("--random-openings", action="store_true",
                    help="use unfiltered random walks instead of bench/balanced_openings.json")
    ap.add_argument("--opening-plies", type=int, nargs=2, default=[2, 8])
    ap.add_argument("--max-opening-eval", type=int, default=0,
                    help="reject random openings whose depth-2 eval exceeds this many cp "
                         "(0 = unfiltered, preserves legacy seed reproducibility)")
    ap.add_argument("--opening-eval-depth", type=int, default=2,
                    help="alpha-beta depth used by --max-opening-eval (default 2)")
    ap.add_argument("--ply-cap", type=int, default=200)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--run", default="bootstrap")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sims", type=int, default=0,
                    help="MCTS simulations per move. 0 plays the raw policy argmax, "
                         "which is the phase-2 criterion; 800 is the phase-3 one")
    ap.add_argument("--batch", type=int, default=16,
                    help="leaves collected per network call (virtual loss fills the batch)")
    ap.add_argument("--c-puct", type=float, default=None)
    ap.add_argument("--fpu", type=float, default=None,
                    help="fixed FPU value (disables parent-relative FPU reduction)")
    ap.add_argument("--fpu-reduction", type=float, default=None,
                    help="parent-relative FPU reduction constant (default 0.25)")
    ap.add_argument("--no-solver", action="store_true",
                    help="disable MCTS-Solver exact mate propagation")
    ap.add_argument("--no-eval-cache", action="store_true",
                    help="disable per-search Zobrist eval cache")
    ap.add_argument("--legacy-mcts", action="store_true",
                    help="subject uses v1 MCTS (FPU=0, no solver, no eval cache)")
    ap.add_argument("--opponent-legacy-mcts", action="store_true",
                    help="opponent uses v1 MCTS (FPU=0, no solver, no eval cache)")
    ap.add_argument("--amp", action="store_true",
                    help="use BF16 autocast during network inference on CUDA")
    ap.add_argument("--no-reuse", action="store_true",
                    help="rebuild the tree every move instead of re-rooting it. The "
                         "ablation for tree reuse: same simulation budget, a root that "
                         "starts empty, and the ms/move to compare it against")
    ap.add_argument("--lookahead", action="store_true",
                    help="one ply of value-head search instead of raw policy argmax. "
                         "Diagnostic only -- the phase-2 criterion is the raw policy")
    args = ap.parse_args()

    if args.games % 2:
        raise SystemExit("--games must be even: every opening is played with both colours")

    rs.set_search_knobs({"use_book": False})

    subject = build_subject(args)
    if args.opponent == "checkpoint":
        if not args.opponent_checkpoint:
            raise SystemExit("--opponent checkpoint needs --opponent-checkpoint PATH")
        opponent = build_net_player(args.opponent_checkpoint, args, _device(args),
                                    "opponent", sims=args.opponent_sims,
                                    legacy_mcts=args.opponent_legacy_mcts)
    elif args.opponent == "random":
        opponent = RandomPlayer(seed=args.seed)
    else:
        opponent = AlphaBetaPlayer(args.depth)

    openings_desc = (args.openings_file or (
        "random" if args.random_openings or args.max_opening_eval > 0
        else ("bench/balanced_openings.json" if os.path.exists(DEFAULT_OPENINGS_FILE) else "random")))
    print("arena: %s vs %s, %d games (%d openings [%s] x 2 colours)"
          % (subject.name, opponent.name, args.games, args.games // 2, openings_desc))
    result = run_match(subject, opponent, args.games, args.seed,
                       tuple(args.opening_plies), args.ply_cap, quiet=False,
                       max_opening_eval=args.max_opening_eval,
                       opening_eval_depth=args.opening_eval_depth,
                       openings_file=args.openings_file,
                       random_openings=args.random_openings)

    print("\n%s vs %s" % (result["subject"], result["opponent"]))
    print("  %d games: +%d =%d -%d" % (result["games"], result["wins"],
                                       result["draws"], result["losses"]))
    print("  score  %.3f +/- %.3f" % (result["score"], result["stderr"]))
    print("  mean game %.0f plies, %.0fs" % (result["mean_plies"], result["seconds"]))
    print("  time/move  %s %.0fms   vs   %s %.0fms   (%.1fx)"
          % (result["subject"], result["subject_ms_per_move"],
             result["opponent"], result["opponent_ms_per_move"],
             result["subject_ms_per_move"] / max(1e-9, result["opponent_ms_per_move"])))
    for reason, count in sorted(result["draw_reasons"].items(), key=lambda kv: -kv[1]):
        print("  draw   %3d  %s" % (count, reason))
    if result["anomalies"]:
        print("  !! %d anomalies: %s" % (len(result["anomalies"]), result["anomalies"][:3]))

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=1)
        print("  written to %s" % args.out)

if __name__ == "__main__":
    main()
