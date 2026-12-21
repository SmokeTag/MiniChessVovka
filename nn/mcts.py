"""Driving the Rust tree from Python: batch the leaves, run the network, hand them back.

The loop is deliberately thin. `engine_rs/src/mcts.rs` owns the tree, the PUCT selection,
virtual loss, terminal resolution and the backup; this module owns the GPU and nothing
else. That split is the phase-3 design decision from docs/ZERO.md -- Rust threads calling
into torch would serialise on the GIL, so instead one Python loop holds the GIL and does
the only work that needs it.

**The mask is implicit and cannot be forgotten.** Rust reads priors only at the legal
actions of the leaf it is expanding and renormalises them, so a plain softmax over all
2,196 logits here is *exactly* a masked softmax: `p_i / sum_{j in legal} p_j` cancels the
partition function and leaves `exp(z_i) / sum_{j in legal} exp(z_j)`. There is no masking
step to get wrong.

**Planes cross the boundary as bytes, not as a list.** `collect` hands back raw f32 that
`np.frombuffer` wraps without copying, and priors go back as a contiguous float32 array
that Rust takes through the buffer protocol in one memcpy. The list form was measured at
most of a self-play ply against ~3ms of GPU: 110k floats each becoming a boxed,
refcounted `PyObject`. Every evaluator therefore receives a numpy array and must return
numpy arrays -- `np.ndarray` in, `(priors, values)` as float32 arrays out.

**A tree can outlive the move it chose.** `Searcher` keeps one across the moves of a game
and re-roots it onto whatever position comes back, so the next search starts with the
subtree under the move played already visited instead of from an empty root. The budget
still counts new simulations only; `tree.root_total_visits` is what the root actually
stands at.
"""
import time

import numpy as np

import minichess_engine as rs

DEFAULT_SIMULATIONS = 800
DEFAULT_BATCH = 16
DEFAULT_C_PUCT = 1.5

# How far below the old root `Searcher` will look for the new position. Two plies is our
# move and the opponent's reply, which is every case a game actually produces; deeper
# would only ever match after a position the searcher was never asked about.
DEFAULT_ADVANCE_DEPTH = 2

# "not given", as distinct from an explicit None, which means "no budget of this kind".
_UNSET = object()

# Consecutive no-growth terminal batches tolerated under a clock budget when the root is
# not solver-proven. A sharp-prior branch (e.g. 0.97 vs 0.004) hitting a repetition draw
# needs a few hundred terminal backups before PUCT lowers its score enough to explore
# sibling moves, while a genuinely exhausted drawn tree still stops in milliseconds rather
# than spinning the clock.
MAX_IDLE_BATCHES = 512

class Evaluator:
    """A network wrapped so the search only ever hands it planes and takes back rows.

    torch is imported here rather than at module scope so that `search` -- which is pure
    tree driving -- can be exercised against any callable, including a deliberately
    ignorant one, without a GPU stack present.

    In and out are numpy arrays. `torch.from_numpy` wraps the buffer `collect` returned
    without copying it, and the priors going back are handed to Rust as a contiguous
    float32 block rather than a list; the round trip used to be the largest single cost
    in self-play.
    """

    def __init__(self, net, device, batch_limit=None, amp=False, jit=True):
        import torch
        self.torch = torch
        self.net = net.eval()
        self.device = device
        self.batch_limit = batch_limit
        self.amp = bool(amp) and str(device).startswith("cuda")
        self.calls = 0
        self.positions = 0
        # Freeze + trace on CUDA to fold BatchNorm into Conv2d and cut Python kernel-launch
        # overhead (measured ~1.7x faster at batch 16 on RTX 5070 Ti).
        if jit and not self.amp and str(device).startswith("cuda"):
            import warnings
            try:
                sample = torch.zeros(
                    (16, rs.ENCODE_PLANES, rs.BOARD_SIZE, rs.BOARD_SIZE),
                    dtype=torch.float32, device=device)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    with torch.inference_mode():
                        self.net = torch.jit.freeze(torch.jit.trace(self.net, sample))
            except Exception:
                pass

    def __call__(self, planes):
        torch = self.torch
        n = planes.size // rs.ENCODE_INPUT_SIZE
        with torch.inference_mode():
            x = torch.from_numpy(planes).view(
                n, rs.ENCODE_PLANES, rs.BOARD_SIZE, rs.BOARD_SIZE)
            x = x.to(self.device, non_blocking=True)
            if self.amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, values = self.net(x)
            else:
                logits, values = self.net(x)
            priors = logits.float().softmax(-1).reshape(-1).cpu().numpy()
            vals = values.float().reshape(-1).cpu().numpy()
        self.calls += 1
        self.positions += n
        return priors, vals

def _new_tree(position, c_puct=DEFAULT_C_PUCT, fpu=None, fpu_reduction=None,
              use_solver=None, use_eval_cache=None):
    return rs.Mcts(
        position,
        c_puct=c_puct,
        fpu=fpu,
        fpu_reduction=fpu_reduction,
        use_solver=use_solver,
        use_eval_cache=use_eval_cache,
    )

def search(position, evaluator, simulations=DEFAULT_SIMULATIONS,
           batch=DEFAULT_BATCH, c_puct=DEFAULT_C_PUCT, time_limit=None,
           tree=None, root_hook=None, fpu=None, fpu_reduction=None,
           use_solver=None, use_eval_cache=None):
    """Search a Rust GameState until the budget runs out and return the finished tree.

    The budget is whichever of `simulations` and `time_limit` is given; either may be
    None, and with both the search stops at the first of the two. A fixed simulation
    count is what a reproducible measurement wants (the arena, the self-play loop); a
    fixed *time* is what an interactive caller wants, because the cost of a simulation
    is a property of the position -- a full-hand middlegame descends further and branches
    wider than an opening -- so the same count is not the same wait twice running.

    The deadline is only checked between batches, and never before the tree has visited
    a child. That is a real granularity, not an oversight: a batch of 16 is a few
    milliseconds, so the overshoot is bounded by one network call, and a search that
    stopped at the bare root would return an unchosen move rather than a fast one.

    `collect` returning nothing means the tree has no new work -- every leaf it can reach
    is terminal, or the batch stalled on a node already awaiting evaluation. Either way
    the loop must stop, or it spins.

    Under a time-only budget (`simulations is None`), the search stops immediately when
    the root is solver-proven (`tree.root_proven`) and no new nodes grow, or after
    `MAX_IDLE_BATCHES` consecutive no-growth terminal batches if the whole tree is
    genuinely exhausted (e.g. a forced draw where every branch hits the ply/repetition
    limit). Stopping on a single no-growth batch would abort whenever a sharp-prior line
    hits a repetition draw before PUCT visits any sibling move. Under a fixed simulation
    budget, it continues resolving in-place (zero GPU cost) until `simulations` is reached
    so visit counts stay comparable and sharp on forced mates.

    `tree` continues a tree the caller has already re-rooted (see `Searcher`), in which
    case `position` is ignored. `root_hook` is called once, as soon as the root is
    expanded and before any deeper descent -- the moment self-play's Dirichlet noise has
    to land, and the only moment at which a fresh tree and a reused one look the same.
    """
    if simulations is None and time_limit is None:
        raise ValueError("a search needs a budget: simulations, time_limit or both")
    deadline = None if time_limit is None else time.monotonic() + time_limit

    if tree is None:
        tree = _new_tree(position, c_puct=c_puct, fpu=fpu, fpu_reduction=fpu_reduction,
                         use_solver=use_solver, use_eval_cache=use_eval_cache)
    if root_hook is not None and tree.root_expanded:
        root_hook(tree)
        root_hook = None

    idle_batches = 0
    has_solver_flag = hasattr(tree, "root_proven")

    while simulations is None or tree.simulations < simulations:
        # The deadline may not cut the search before it has chosen anything. A tree with
        # only its root expanded has no visited children, so `best_move` falls through to
        # whichever edge comes first -- a worse move than the raw policy's, returned with
        # no sign that the budget was the problem. So the first two rounds always run: a
        # batch is a few milliseconds, and a budget that cannot afford one could not have
        # been honoured anyway.
        if deadline is not None and tree.simulations > 1 and time.monotonic() >= deadline:
            break
        want = batch if simulations is None else min(
            batch, max(1, simulations - tree.simulations))
        nodes_before = tree.nodes
        sims_before = tree.simulations
        raw = tree.collect(want)
        if raw:
            idle_batches = 0
            # Zero-copy view of the bytes Rust just handed over; the array keeps them
            # alive for as long as the evaluator holds it.
            priors, values = evaluator(np.frombuffer(raw, dtype=np.float32))
            tree.expand(priors, values)
            if root_hook is not None and tree.root_expanded:
                root_hook(tree)
                root_hook = None
        else:
            if tree.simulations == sims_before:
                # Zero progress at all (e.g. terminal root or stalled batch).
                break
            if simulations is None and tree.nodes == nodes_before:
                if not has_solver_flag or tree.root_proven:
                    # Solver proved the root (mate or forced loss), or a minimal tree
                    # without solver state stopped growing.
                    break
                idle_batches += 1
                if idle_batches >= MAX_IDLE_BATCHES:
                    # Every reachable branch is terminal (e.g. forced draw): stop instead
                    # of spinning the clock.
                    break
            else:
                idle_batches = 0
    return tree

class Searcher:
    """One tree carried across the moves of a game, re-rooted rather than rebuilt.

    The subtree under the move that was played is already the correct tree for the
    position that follows, and throwing it away costs roughly half the search: the same
    budget then buys a root that stands at `simulations + whatever was banked` visits.

    Reuse is keyed on the **position**, not on a move the caller reports: `search` asks
    the tree whether the position it is handed lies within `advance_depth` plies of the
    current root and starts a new tree when it does not. That makes every misuse a
    rebuild rather than a wrong answer -- a new game, a takeback, a jump to an analysis
    position -- and means callers with no notion of "a game" (the GUI's per-move thread)
    need no extra bookkeeping.

    The tree is not thread-*affine* -- the GUI builds it on one per-move `AIThread` and
    reuses it on the next -- but it is not thread-*safe*: one tree belongs to one line of
    play, and two searches running at once need two searchers. `nn.backend` is what
    enforces that for the GUI, whose abandoned searches outlive the move that started
    them.
    """

    def __init__(self, evaluator, simulations=DEFAULT_SIMULATIONS, batch=DEFAULT_BATCH,
                 c_puct=DEFAULT_C_PUCT, time_limit=None,
                 advance_depth=DEFAULT_ADVANCE_DEPTH, reuse=True,
                 fpu=None, fpu_reduction=None, use_solver=None, use_eval_cache=None):
        self.evaluator = evaluator
        self.simulations = simulations
        self.batch = batch
        self.c_puct = c_puct
        self.time_limit = time_limit
        self.advance_depth = advance_depth
        self.reuse = reuse
        self.fpu = fpu
        self.fpu_reduction = fpu_reduction
        self.use_solver = use_solver
        self.use_eval_cache = use_eval_cache
        self.tree = None
        # Diagnostics: how often reuse actually happened and how many visits it saved.
        self.reused = 0
        self.rebuilt = 0
        self.banked = 0

    def reset(self):
        """Forget the tree. Not required for correctness -- a position the tree cannot
        reach rebuilds on its own -- but it releases the nodes at the end of a game."""
        self.tree = None

    def search(self, position, simulations=_UNSET, time_limit=_UNSET, root_hook=None):
        """Search `position`, reusing the tree when it can reach it.

        `simulations` and `time_limit` override this searcher's own budget for one move;
        passing `None` explicitly *removes* that budget, which is why the default is a
        sentinel rather than None -- the GUI hands over a time and no simulation cap.
        """
        tree = None
        if self.reuse and self.tree is not None:
            if self.tree.advance_to(position, self.advance_depth) is not None:
                tree = self.tree
                self.reused += 1
                self.banked += tree.root_total_visits
        if tree is None:
            self.rebuilt += 1
        self.tree = search(
            position, self.evaluator,
            simulations=self.simulations if simulations is _UNSET else simulations,
            batch=self.batch, c_puct=self.c_puct,
            time_limit=self.time_limit if time_limit is _UNSET else time_limit,
            tree=tree, root_hook=root_hook,
            fpu=self.fpu, fpu_reduction=self.fpu_reduction,
            use_solver=self.use_solver, use_eval_cache=self.use_eval_cache)
        return self.tree

def best_move(position, evaluator, **kwargs):
    tree = search(position, evaluator, **kwargs)
    return tree.best_move(), tree

def visit_distribution(tree, temperature=1.0):
    """Root visit counts as a probability vector over `tree.root_visits()` order.

    Temperature 0 is argmax. Above 0 the counts are raised to `1/temperature` and
    normalised -- AlphaZero's rule, used for the opening plies of self-play so that games
    diverge, and for the policy target itself at temperature 1.
    """
    entries = tree.root_visits()
    counts = np.array([v for _, v in entries], dtype=np.float64)
    if counts.sum() == 0:
        counts = np.ones_like(counts)
    if temperature <= 0:
        out = np.zeros_like(counts)
        out[counts.argmax()] = 1.0
        return [m for m, _ in entries], out
    scaled = counts ** (1.0 / temperature)
    return [m for m, _ in entries], scaled / scaled.sum()
