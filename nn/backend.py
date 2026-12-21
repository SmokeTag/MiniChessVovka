"""The network as an engine the rest of the app can play against.

This is the phase-5 seam: something with the same contract as
`ai.find_best_move_with_score` -- `(move, white_relative_score)` -- that the GUI can
select instead of the alpha-beta search.

**Importing this module does not import torch.** `available()` answers without it, and
the network is only loaded when a move is actually asked for, from inside the background
`AIThread`. So a user who never selects the network never pays the 3 GB of CUDA, and the
GUI's "the search never blocks the UI" invariant covers the several seconds of first
load for a user who does.

**The move comes from MCTS, not from the policy head alone.** `nn/mcts.py` drives the
Rust tree (`engine_rs/src/mcts.rs`) with this network as its leaf evaluator and the move
is the most-visited root child. The difference is not marginal: on the same weights
`docs/ZERO.md` measures the raw policy argmax at 0.185 against depth-2 alpha-beta and the
tree at 0.833, because in this variant one hanging piece loses the game and search is
what stops a policy that is right half the time from hanging one. `nn/arena.py`'s
`PolicyPlayer` is where the searchless policy still lives, for measuring the phase-2
criterion.

**The budget is time, not simulations.** A simulation costs whatever the position makes
it cost -- a full-hand middlegame descends further and branches wider than an opening --
so a fixed count is not a fixed wait, and a wait is the thing an interactive caller is
actually spending. The arena and the self-play loop keep counting simulations, which is
what a reproducible measurement needs; see `nn.mcts.search`, which takes either.

The score reported is the root's mean value, put back through the checkpoint's value
scale. It is **not a calibrated position assessment** -- the value head carries a
side-to-move bias from its teacher set (docs/ZERO.md) -- which is why the GUI labels the
readout `network` rather than naming a depth.
"""
import glob
import math
import os
import re
import threading

import minichess_engine as rs

from nn import paths

ENV_CHECKPOINT = "MINIZERO_CHECKPOINT"

# atanh(1) is infinite, and the value head does reach +-1 on decided positions.
VALUE_CLAMP = 0.999

# Centipawn scale for self-play outcome heads (trained on z in [-1, 1] with
# value_scale=1.0). Using 1.0 * atanh(v) would collapse winning scores to +-0.01 pawns.
DEFAULT_CP_SCALE = 400.0

# Seconds of search per move when the caller names no budget. The GUI's ladder
# (`settings.NET_TIME_CHOICES`) carries the same value as its default: at the ~8k
# simulations/s this machine reaches from the opening, half a second buys a search past
# the 2,400 that drew level with depth-6 alpha-beta (docs/ZERO.md), at about the wall
# clock depth 6 costs.
DEFAULT_THINK_SECONDS = 0.5

# Leaves handed to the network per call. Virtual loss is what makes a batch worth more
# than one simulation, and it is worth ~8x at 16 (800 sims: 1.08s at batch 1, 0.13s at
# batch 16). Not raised further: the bottleneck above this size is marshalling the planes
# across PyO3 rather than the GPU -- this is a 0.5M-parameter network -- while a wider
# batch explores more of the tree under a loss that has not happened, which costs
# accuracy for no speed.
DEFAULT_BATCH = 16

_lock = threading.Lock()
_loaded = None

def _milestone_version(path):
    """Parse leading v<major>.<minor>... from a tracked weights/ milestone dir."""
    name = os.path.basename(os.path.dirname(path))
    match = re.match(r"^v(\d+(?:\.\d+)*)", name)
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))

def find_checkpoint():
    """$MINIZERO_CHECKPOINT, else the highest-version tracked milestone under weights/,
    else the most recently written best.pt under $MINIZERO_DATA/checkpoints/.

    Tracked milestones in weights/ hold curated strongest nets (e.g. v0.5); experimental
    self-play runs under $MINIZERO_DATA/zero/ can be tested anytime via $MINIZERO_CHECKPOINT.
    """
    override = os.environ.get(ENV_CHECKPOINT)
    if override:
        return os.path.abspath(os.path.expanduser(override))

    weights_root = os.path.join(paths.repo_root(), "weights")
    milestones = glob.glob(os.path.join(weights_root, "*", "best.pt"))
    versioned = [(ver, p) for p in milestones if (ver := _milestone_version(p)) is not None]
    if versioned:
        return max(versioned, key=lambda item: (item[0], os.path.getmtime(item[1])))[1]

    root = paths.subdir("checkpoints", create=False)
    found = glob.glob(os.path.join(root, "*", "best.pt"))
    if not found:
        return None
    return max(found, key=os.path.getmtime)

def available():
    """Whether there is a network to play, answered **without importing torch.**"""
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        return False
    path = find_checkpoint()
    return bool(path and os.path.exists(path))

def unavailable_reason():
    """Why `available()` is False, phrased for a toast. None when it is True.

    Must agree with `available()` on every branch: it asks whether the checkpoint
    *exists*, not merely whether one is configured, or a bad MINIZERO_CHECKPOINT would
    make the GUI format None into its message.
    """
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        return "torch is not installed — see requirements-nn.txt"
    path = find_checkpoint()
    if not path:
        return "no trained checkpoint — run `python -m nn.train` first"
    if not os.path.exists(path):
        return "no checkpoint at %s" % path
    return None

class _LockedEvaluator:
    """Serialize GPU forward passes if an AI move and a hint search overlap."""

    def __init__(self, evaluator, lock):
        self.evaluator = evaluator
        self.lock = lock

    def __call__(self, planes):
        with self.lock:
            return self.evaluator(planes)


class _Network:
    def __init__(self, path):
        import torch
        from nn.model import load_checkpoint

        self.path = path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net, self.meta = load_checkpoint(path, device=self.device)
        self.net.eval()
        # Teacher checkpoints stamp the centipawn scale their targets used (e.g. 2000);
        # self-play checkpoints stamp 1.0 because targets are game outcomes in [-1, 1],
        # so convert those with the standard 400cp logistic scale for display.
        raw_scale = float(self.meta.get("value_scale", DEFAULT_CP_SCALE))
        self.value_scale = DEFAULT_CP_SCALE if raw_scale <= 1.0 else raw_scale
        self.eval_lock = threading.Lock()
        self.evaluator = None
        # One tree carried between moves. `Searcher` matches on the position, not on a
        # move it was told about, so this needs no notion of a game: after the engine
        # moves and the human replies the new position is two plies down and the subtree
        # under it is kept, while a new game, a takeback or a loaded position simply
        # fails to match and starts a fresh tree.
        self.searcher = None
        # Held for the length of a search. The tree crosses threads freely -- the GUI
        # runs every move on a fresh `AIThread` -- but it belongs to one line of play,
        # and the GUI abandons a thread without joining it on a takeback, a new game or
        # an AI toggle. A search that finds the tree busy therefore gets its own rather
        # than interleaving descents with the search that was left running.
        self.searcher_busy = threading.Lock()
        self.last_simulations = 0
        self.last_nodes = 0
        self.last_root_visits = 0
        self._warm_up(torch)

    def _warm_up(self, torch):
        """Pay CUDA's first-call and JIT-trace cost here rather than out of the first move's budget.

        The first forward pass on a fresh device builds the context and picks kernels,
        which took ~250ms on this machine -- an entire default think time, so the first
        network move came back after **one** simulation and was effectively unchosen.
        Loading already happens on the background `AIThread`, where the "search never
        blocks the UI" invariant covers a slow start; a move does not have that excuse.
        """
        from nn import mcts
        import numpy as np

        self.evaluator = _LockedEvaluator(mcts.Evaluator(self.net, self.device), self.eval_lock)
        sizes = (1, 2, 4, 8, DEFAULT_BATCH) if self.device.type == "cuda" else (1,)
        for n in sizes:
            self.evaluator(np.zeros(n * rs.ENCODE_INPUT_SIZE, dtype=np.float32))
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def label(self):
        top1 = self.meta.get("metrics", {}).get("top1")
        run = self.meta.get("run", os.path.basename(os.path.dirname(self.path)))
        if top1 is None:
            return "network · %s" % run
        return "network · %s · top1 %.0f%%" % (run, 100 * top1)

    def _run_search(self, gamestate, seconds=None, simulations=None, batch=None):
        import ai
        from nn import mcts

        if seconds is None and simulations is None:
            seconds = DEFAULT_THINK_SECONDS
        if self.evaluator is None:
            self.evaluator = _LockedEvaluator(mcts.Evaluator(self.net, self.device), self.eval_lock)
        if self.searcher is None:
            self.searcher = mcts.Searcher(self.evaluator, batch=batch or DEFAULT_BATCH)

        synced = ai._sync_to_rust(gamestate)
        shared = self.searcher_busy.acquire(blocking=False)
        searcher = self.searcher if shared else mcts.Searcher(
            self.evaluator, batch=batch or DEFAULT_BATCH, reuse=False)
        try:
            tree = searcher.search(synced, simulations=simulations, time_limit=seconds)
        finally:
            if shared:
                self.searcher_busy.release()
        self.last_simulations = tree.simulations
        self.last_nodes = tree.nodes
        self.last_root_visits = tree.root_total_visits
        return tree, synced

    def best_move(self, gamestate, seconds=None, simulations=None, batch=None):
        """MCTS from this position: `(move, white_relative_score)`.

        `seconds` and `simulations` are both optional and both may be given, in which
        case the search stops at whichever comes first; with neither, it searches for
        `DEFAULT_THINK_SECONDS`.
        """
        import ai

        tree, _synced = self._run_search(
            gamestate, seconds=seconds, simulations=simulations, batch=batch)
        move = tree.best_move()
        if move is None:
            return None, None
        # Promotion case encodes colour and the two generators pick it differently;
        # ai._normalize_promotion is the single reconciliation point (CLAUDE.md).
        move = ai._normalize_promotion(move, gamestate.current_turn)
        # The root's mean value is in the frame of the side to move there, exactly like
        # the value head's own output, so it takes the same flip into white-relative.
        return move, self._centipawns(
            float(tree.value), gamestate.current_turn, proven=bool(tree.root_proven))

    def top_moves(self, gamestate, top_n=1, seconds=None, simulations=None, batch=None):
        """Top `top_n` MCTS root moves ranked best-first: `[(move, white_relative_score)]`.

        Unlike alpha-beta MultiPV, ranked lines from MCTS come from the single tree at
        no extra search cost. Rank 1 always matches `tree.best_move()` (respecting
        MCTS-Solver forced mates even when another move collected more visits earlier);
        remaining moves follow root visit order.
        """
        import ai

        if gamestate.needs_promotion_choice:
            return []
        legal_moves = gamestate.get_all_legal_moves()
        if not legal_moves:
            return []
        if len(legal_moves) == 1:
            return [(legal_moves[0], None)]

        top_n = max(1, int(top_n))
        tree, synced = self._run_search(
            gamestate, seconds=seconds, simulations=simulations, batch=batch)
        turn = gamestate.current_turn
        best = tree.best_move()
        if best is not None:
            best = ai._normalize_promotion(best, turn)

        # Policy priors let us order unvisited runner-ups when MCTS stops early (e.g.
        # after MCTS-Solver proves a forced mate on move 1) instead of dropping them.
        prior_by_move = {}
        for (mv, _v), prior in zip(tree.root_visits(), tree.root_priors()):
            prior_by_move[ai._normalize_promotion(mv, turn)] = float(prior)

        # tree.root_stats() is [(action_index, visits, q_mover_frame)], most-visited first.
        entries = []
        for action_idx, visits, q_val in tree.root_stats():
            mv = rs.action_index_to_move(synced, int(action_idx))
            if mv is None:
                continue
            mv = ai._normalize_promotion(mv, turn)
            entries.append((mv, int(visits), float(q_val)))

        visited = [e for e in entries if e[1] > 0]
        unvisited = sorted(
            (e for e in entries if e[1] == 0),
            key=lambda e: prior_by_move.get(e[0], 0.0),
            reverse=True,
        )
        ordered = visited + unvisited
        if best is not None:
            best_idx = next((i for i, e in enumerate(ordered) if e[0] == best), None)
            if best_idx is not None:
                ordered.insert(0, ordered.pop(best_idx))
            else:
                ordered.insert(0, (best, 1, float(tree.value)))

        ranked = []
        for rank, (mv, visits, q_val) in enumerate(ordered[:top_n]):
            if rank == 0 and tree.root_proven:
                score = self._centipawns(float(tree.value), turn, proven=True)
            elif visits > 0:
                score = self._centipawns(q_val, turn)
            else:
                score = None
            ranked.append((mv, score))
        return ranked

    def _centipawns(self, value, turn, proven=False):
        """Value head -> the white-relative centipawns everything else in the app speaks.

        The head answers in the frame of the side to move, because the input is
        canonicalised that way; scores are white-relative everywhere else (CLAUDE.md), so
        the sign follows the same flip the board does.
        """
        if proven and abs(value) >= VALUE_CLAMP:
            cp = float(rs.CHECKMATE_SCORE) if value > 0 else -float(rs.CHECKMATE_SCORE)
            return cp if turn == "w" else -cp
        clamped = max(-VALUE_CLAMP, min(VALUE_CLAMP, value))
        centipawns = self.value_scale * math.atanh(clamped)
        return float(centipawns if turn == "w" else -centipawns)

def load(path=None):
    """The loaded network, loading it on first use. Safe to call from any thread."""
    global _loaded
    with _lock:
        target = path or find_checkpoint()
        if target is None:
            raise RuntimeError(unavailable_reason() or "no checkpoint")
        if _loaded is None or _loaded.path != target:
            _loaded = _Network(target)
        return _loaded

def unload():
    """Drop the loaded network. Used when switching back to alpha-beta."""
    global _loaded
    with _lock:
        _loaded = None

def describe():
    try:
        return load().label()
    except Exception as exc:
        return "network unavailable — %s" % exc

def find_best_move_with_score(gamestate, depth=None, seconds=None, simulations=None):
    """Same contract as `ai.find_best_move_with_score`.

    `depth` is accepted and ignored so the caller does not have to know which engine it
    is talking to: an MCTS budget is time or simulations, and there is no depth to set.
    """
    return load().best_move(gamestate, seconds=seconds, simulations=simulations)

def find_best_move(gamestate, depth=None, seconds=None, simulations=None):
    return find_best_move_with_score(gamestate, seconds=seconds,
                                     simulations=simulations)[0]

def find_top_moves(gamestate, top_n=1, depth=None, seconds=None, simulations=None):
    """Ranked top-`top_n` MCTS moves with white-relative scores, for GUI hints."""
    return load().top_moves(
        gamestate, top_n=top_n, seconds=seconds, simulations=simulations)

def last_search_stats():
    """(simulations, nodes) from the most recent search, or (0, 0). For a readout that
    says what the time budget actually bought.

    `simulations` is what this move paid for. The root may stand higher than that --
    `last_root_visits` -- because the tree is re-rooted rather than rebuilt between
    moves; reporting the paid-for number keeps the readout an honest answer to "what did
    that second buy".
    """
    net = _loaded
    return (net.last_simulations, net.last_nodes) if net else (0, 0)
