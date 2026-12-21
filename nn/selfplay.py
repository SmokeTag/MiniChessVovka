"""Tabula rasa self-play: MCTS games against itself, written as training records.

This is the generator phase 3 actually needs, and it replaces `nn.teacher` rather than
extending it. A teacher record carries the *alpha-beta* verdict on a position -- one best
move and a centipawn score. A self-play record carries what the search itself believed:
the full root visit distribution as the policy target, and the eventual game result as the
value target. No alpha-beta anywhere, which is the whole point of going zero.

**Root Dirichlet noise is applied here, in Python, not in the Rust tree.** It is mixed
into the root's priors the moment the root is expanded, over the legal moves and only
those -- `tree.root_priors()` is already one entry per legal move, so this reproduces
AlphaZero's rule exactly:

    P(s,a) = (1 - eps) * p_a + eps * eta_a,   eta ~ Dir(alpha) over legal actions only

Spreading Dir over all 2,196 logits and letting Rust renormalise would *not* be the same
rule -- the noise mass landing on illegal actions is discarded, so the effective epsilon
shrinks by a random amount that depends on the branching factor. That difference is silent
and would only show up as self-play that never explores.

It goes in through `set_root_priors` rather than by perturbing the evaluator's answer,
because with tree reuse the root usually arrives **already expanded** from the previous
move's search: there is no "first evaluator call" left to intercept. `nn.mcts.search`
calls the hook at the one moment both cases share.

**One tree per game, re-rooted after every move** (`nn.mcts.Searcher`). The subtree under
the move just played is the right tree for the position that follows, so the next search
starts with those visits banked. The `--sims` budget still counts new simulations, which
keeps a number comparable across runs; `tree.root_total_visits` is where the root actually
ended up. The policy target is the visit distribution *including* what was banked -- the
banked visits are simulations of this same position by this same network, so a record
written after a re-rooting carries a sharper target than the budget alone would buy,
which is the point of doing it.

Records reuse `teacher.restore`'s field names (fen/ply/ply_limit/reps) so the same
position-not-encoding indirection applies: a plane-layout change costs a re-encode, not a
regenerated night of games.
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from nn import paths

# AlphaZero's chess numbers, scaled to this game's branching factor. Their alpha is
# 0.3 for chess (~35 legal moves); minihouse averages ~22 with drops, so a slightly
# flatter draw is right. eps is the paper's 0.25 unchanged.
DIRICHLET_ALPHA = 0.5
DIRICHLET_EPS = 0.25

# Temperature 1 for the opening, then argmax. AlphaZero uses 30 plies of full chess;
# minihouse games are far shorter (a random net mates in 13-47 plies), so 12 keeps the
# sampled window a comparable *fraction* of the game rather than most of it.
TEMP_PLIES = 12

DEFAULT_SIMS = 400
DEFAULT_BATCH = 128
DEFAULT_CONCURRENT = 1
PLY_LIMIT = 200

# Every game starting from the initial position funnels a run into a handful of lines.
# Measured on 5,000 games at 800 sims: ply 2 holds **60** distinct positions, 3,229 games
# open with the same move, and past the temperature window distinct/records flatlines at
# ~27% because all the variety is inherited from the opening and play is argmax after it.
# A network that has fit that distribution has nothing left to learn from it, which is what
# a plateau looks like -- and why more games, more simulations and more capacity all
# measured null against zero2's.
#
# A short uniformly-random legal prefix is the standard remedy (KataGo, Leela). It needs no
# outside knowledge and is the only lever here that widens coverage *independently of how
# peaked the search is* -- raising eps or the temperature window cannot, because both
# sample from a visit distribution whose max is already 0.78.
OPENING_PLIES = 0


def _quiet_depth_eval(rs, gs, depth=2):
    """White-relative alpha-beta score in cp on a Rust GameState, suppressing stderr."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    old2 = os.dup(2)
    os.dup2(devnull, 2)
    try:
        _, score = rs.find_best_move_with_score(gs, depth=depth)
    finally:
        os.dup2(old2, 2)
        os.close(old2)
        os.close(devnull)
    return float(score)


def opening_state(rs, rng, max_plies, tries=50, max_eval=0, eval_depth=2):
    """A fresh game, after 0..max_plies uniformly random legal moves.

    Drawn per game rather than fixed, so the true on-policy opening is still played about
    `1/(max_plies+1)` of the time and the run keeps a foot in its own distribution.

    When `max_eval > 0`, rejects random walks whose `eval_depth`-ply alpha-beta score
    exceeds `max_eval` cp in magnitude (k=0 initial position is always accepted). This
    prevents ~35% of self-play games from starting already busted by a random blunder.

    Restarts the walk instead of backing up: a prefix that mates, stalemates or leaves one
    reply is rare, and a fresh draw is cheaper than an undo path. `gs.ply` ends equal to
    the number of moves played, so the encoder's progress plane and the repetition planes
    stay truthful -- the position is reached by a real sequence, not injected.
    """
    if max_plies <= 0:
        gs = rs.GameState()
        gs.setup_initial_board()
        gs.ply_limit = PLY_LIMIT
        return gs
    limit = max(tries, 200) if max_eval > 0 else tries
    for _ in range(limit):
        gs = rs.GameState()
        gs.setup_initial_board()
        gs.ply_limit = PLY_LIMIT
        n_plies = int(rng.integers(0, max_plies + 1))
        ok = True
        for _ in range(n_plies):
            legal = gs.get_all_legal_moves()
            if not legal:
                ok = False
                break
            if not gs.make_move(legal[int(rng.integers(len(legal)))], False):
                ok = False
                break
            if gs.needs_promotion_choice:
                piece = ["R", "N", "B"][int(rng.integers(3))]
                # current_turn has already flipped, so "b" to move means White promoted.
                gs.complete_promotion(piece if gs.current_turn == "b" else piece.lower())
            gs.check_game_over()
            if gs.checkmate or gs.stalemate or gs.is_draw:
                ok = False
                break
        if ok and len(gs.get_all_legal_moves()) >= 2:
            if max_eval > 0 and n_plies > 0:
                if abs(_quiet_depth_eval(rs, gs, depth=eval_depth)) > max_eval:
                    continue
            return gs
    gs = rs.GameState()
    gs.setup_initial_board()
    gs.ply_limit = PLY_LIMIT
    return gs


def _apply_root_noise(tree, rng, alpha, eps):
    """Mix Dirichlet noise into the root's priors, in place, over the legal moves."""
    p = np.asarray(tree.root_priors(), dtype=np.float64)
    if p.size == 0:
        return
    total = p.sum()
    p = p / total if total > 0 else np.full(p.size, 1.0 / p.size)
    eta = rng.dirichlet([alpha] * p.size)
    tree.set_root_priors(((1.0 - eps) * p + eps * eta).astype(np.float32))


def search_with_root_noise(searcher, gs, rng, sims, alpha, eps):
    """One move's search, with the root's priors perturbed as soon as they are set.

    The noise is a hook rather than a flag on `nn.mcts.search`: it belongs to self-play,
    and an arena game or a GUI move must never get it.
    """
    return searcher.search(gs, simulations=sims,
                           root_hook=lambda t: _apply_root_noise(t, rng, alpha, eps))


def play_game(evaluator, rs, rng, sims, batch, alpha, eps, temp_plies,
              opening_plies=OPENING_PLIES, full_sims=0, full_frac=0.0,
              max_opening_eval=0):
    """One self-play game. Returns the records, with `z` filled in from the result.

    The random opening prefix, if any, produces **no records** -- there is no search behind
    those moves and so no policy target. The positions after it are trained on normally and
    the game result labels them like any other.

    **Playout cap randomization** (Wu 2019): with `full_sims > 0`, each move is searched at
    `full_sims` with probability `full_frac` and at `sims` otherwise. Only a full search
    leaves a policy target; a cheap one leaves `visits` empty and the record trains the
    value head alone from the game result. The game itself is played from whichever search
    ran, so the positions the network sees are shaped by the cheap searches and the policy
    it copies by the deep ones -- the two things a single `--sims` changes together.
    """
    from nn import mcts

    # One tree for the whole game: every move re-roots it onto the position played
    # rather than starting from an empty root.
    searcher = mcts.Searcher(evaluator, simulations=sims, batch=batch)

    gs = opening_state(rs, rng, opening_plies, max_eval=max_opening_eval)

    pending = []
    result_white = 0.0

    while True:
        if gs.check_game_over() or gs.is_terminal_draw():
            if gs.checkmate:
                # `current_turn` is the side to move, i.e. the side that was mated.
                result_white = -1.0 if gs.current_turn == "w" else 1.0
            else:
                result_white = 0.0
            break
        legal_moves = gs.get_all_legal_moves()
        if not legal_moves:
            result_white = 0.0
            break

        fen = rs.to_fen(gs)
        turn = gs.current_turn
        # Without a cap every move is a full search at `sims`. The short-circuit keeps the
        # plain loop from drawing a random number, so its rng stream -- and a same-seed
        # control's games -- is exactly what it was before the cap existed.
        capped = full_sims > 0
        full = not capped or rng.random() < full_frac
        budget = full_sims if capped and full else sims
        tree = search_with_root_noise(searcher, gs, rng, budget, alpha, eps)

        entries = tree.root_visits() if hasattr(tree, "root_visits") else tree.root_moves()
        if not entries:
            result_white = 0.0
            break

        moves = [m for m, _ in entries]
        counts = np.array([c for _, c in entries], dtype=np.float64)
        if counts.sum() == 0:
            counts = np.ones_like(counts)

        # The policy target is the visit distribution at temperature 1, always --
        # temperature only ever affects which move gets *played*. A cheap search
        # (playout cap randomization, above) writes no target at all: `visits` is empty
        # and the trainer reads that as "value only".
        target = counts / counts.sum()
        pending.append({
            "fen": fen,
            "turn": turn,
            "ply": int(gs.ply),
            "ply_limit": int(gs.ply_limit),
            "reps": int(gs.repetition_count()),
            "q": float(tree.value),
            "visits": [[int(rs.move_to_action_index(gs, m)), float(p)]
                       for m, p in zip(moves, target) if p > 0] if full else [],
            "n_legal": len(legal_moves),
        })

        if gs.ply < temp_plies:
            pick = rng.choice(len(moves), p=target)
        else:
            pick = int(counts.argmax())
        gs.make_move(moves[pick])

    for rec in pending:
        # Value is in the mover's own frame, like the teacher's -- the network is
        # canonicalised to the side to move, so the sign follows the same flip.
        rec["z"] = result_white if rec["turn"] == "w" else -result_white
    return pending, result_white


class _GameSlot:
    __slots__ = ("gs", "tree", "pending", "fen", "turn", "legal_moves",
                 "budget", "full", "noise_applied")

    def __init__(self, gs):
        self.gs = gs
        self.tree = None
        self.pending = []
        self.fen = ""
        self.turn = "w"
        self.legal_moves = []
        self.budget = 0
        self.full = True
        self.noise_applied = False


def play_games_batched(evaluator, rs, rng, claim_fn, on_finished, concurrent,
                       sims, batch, alpha, eps, temp_plies,
                       opening_plies=OPENING_PLIES, full_sims=0, full_frac=0.0,
                       max_opening_eval=0):
    """Play games concurrently so one GPU call evaluates leaves across many independent trees.

    Instead of cranking intra-tree `batch=128` (which dilutes a 200-sim search via virtual
    loss across almost every legal move), each tree runs with a small `batch` (e.g. 4-8)
    and `concurrent` games (e.g. 32) are batched together into one GPU forward pass.
    """
    from nn import mcts

    leaf_bytes = rs.ENCODE_INPUT_SIZE * 4
    act_space = rs.ACTION_SPACE

    def finish_game(slot, result_white):
        for rec in slot.pending:
            rec["z"] = result_white if rec["turn"] == "w" else -result_white
        on_finished(slot.pending, result_white)

    def prepare_move(slot):
        """Advance slot to its next search, or finalize the game and return False."""
        gs = slot.gs
        if gs.check_game_over() or gs.is_terminal_draw():
            if gs.checkmate:
                res = -1.0 if gs.current_turn == "w" else 1.0
            else:
                res = 0.0
            finish_game(slot, res)
            return False
        legal = gs.get_all_legal_moves()
        if not legal:
            finish_game(slot, 0.0)
            return False

        slot.fen = rs.to_fen(gs)
        slot.turn = gs.current_turn
        slot.legal_moves = legal
        capped = full_sims > 0
        slot.full = (not capped) or (rng.random() < full_frac)
        slot.budget = full_sims if (capped and slot.full) else sims

        if slot.tree is None or slot.tree.advance_to(gs, mcts.DEFAULT_ADVANCE_DEPTH) is None:
            slot.tree = mcts._new_tree(gs, c_puct=mcts.DEFAULT_C_PUCT)
        slot.noise_applied = False
        if slot.tree.root_expanded:
            _apply_root_noise(slot.tree, rng, alpha, eps)
            slot.noise_applied = True
        return True

    def commit_move(slot):
        """Record the completed move, play it on `slot.gs`, and prepare the next move."""
        tree = slot.tree
        gs = slot.gs
        entries = tree.root_visits() if hasattr(tree, "root_visits") else tree.root_moves()
        if not entries:
            finish_game(slot, 0.0)
            return False
        moves = [m for m, _ in entries]
        counts = np.array([c for _, c in entries], dtype=np.float64)
        if counts.sum() == 0:
            counts = np.ones_like(counts)
        target = counts / counts.sum()
        slot.pending.append({
            "fen": slot.fen,
            "turn": slot.turn,
            "ply": int(gs.ply),
            "ply_limit": int(gs.ply_limit),
            "reps": int(gs.repetition_count()),
            "q": float(tree.value),
            "visits": [[int(rs.move_to_action_index(gs, m)), float(p)]
                       for m, p in zip(moves, target) if p > 0] if slot.full else [],
            "n_legal": len(slot.legal_moves),
        })
        if gs.ply < temp_plies:
            pick = rng.choice(len(moves), p=target)
        else:
            pick = int(counts.argmax())
        gs.make_move(moves[pick])
        return prepare_move(slot)

    def spawn_slot():
        while claim_fn():
            slot = _GameSlot(opening_state(rs, rng, opening_plies, max_eval=max_opening_eval))
            if prepare_move(slot):
                return slot
        return None

    slots = []
    for _ in range(max(1, concurrent)):
        s = spawn_slot()
        if s is None:
            break
        slots.append(s)

    while slots:
        collected = []
        alive = []
        for slot in slots:
            while True:
                if slot.tree.simulations >= slot.budget:
                    if not commit_move(slot):
                        slot = spawn_slot()
                        if slot is None:
                            break
                    continue
                want = min(batch, max(1, slot.budget - slot.tree.simulations))
                sims_before = slot.tree.simulations
                raw = slot.tree.collect(want)
                if raw:
                    n_leaves = len(raw) // leaf_bytes
                    collected.append((slot, raw, n_leaves))
                    alive.append(slot)
                    break
                if slot.tree.simulations == sims_before:
                    # Zero progress possible (terminal/saturated): commit this move now.
                    if not commit_move(slot):
                        slot = spawn_slot()
                        if slot is None:
                            break
        slots = alive

        if not collected:
            continue

        if len(collected) == 1:
            planes = np.frombuffer(collected[0][1], dtype=np.float32)
        else:
            planes = np.concatenate([np.frombuffer(r, dtype=np.float32) for _, r, _ in collected])
        priors, values = evaluator(planes)

        offset = 0
        next_slots = []
        for slot, _raw, n_leaves in collected:
            p_slice = priors[offset * act_space:(offset + n_leaves) * act_space]
            v_slice = values[offset:offset + n_leaves]
            offset += n_leaves
            slot.tree.expand(p_slice, v_slice)
            if not slot.noise_applied and slot.tree.root_expanded:
                _apply_root_noise(slot.tree, rng, alpha, eps)
                slot.noise_applied = True
            if slot.tree.simulations >= slot.budget:
                if not commit_move(slot):
                    slot = spawn_slot()
            if slot is not None:
                next_slots.append(slot)
        slots = next_slots


# How many games are left in this batch, and how many have finished -- shared by every
# worker in the pool. Installed by `generate` through the Pool initializer: a synchronized
# ctypes value cannot be pickled through `map`, only inherited at process creation.
_CLAIM = None
_DONE = None
_TOTAL = 0
_STARTED = 0.0
_EVERY = 0

# Games between progress lines. An iteration is over an hour of silence otherwise -- the
# only visible progress was the shard files growing on disk, which is not a thing anyone
# should have to know to look at.
PROGRESS_EVERY = 500

# Written into a self-play directory once every game is on disk. See `generate`.
COMPLETE = "COMPLETE"


def _init_pool(claim, done, total, started, every):
    global _CLAIM, _DONE, _TOTAL, _STARTED, _EVERY
    _CLAIM, _DONE, _TOTAL, _STARTED, _EVERY = claim, done, total, started, every


def _record_done():
    """Count a finished game; every `_EVERY` of them, say where the batch is.

    Whichever worker happens to land on the multiple prints it, so exactly one line
    appears per milestone. The counter is read under its lock and printed outside it --
    a worker holding the lock through an I/O call would stall the other seven.
    """
    if _DONE is None:
        return
    with _DONE.get_lock():
        _DONE.value += 1
        n = _DONE.value
    if _EVERY and n % _EVERY == 0:
        el = time.time() - _STARTED
        rate = n / el if el else 0.0
        left = (_TOTAL - n) / rate if rate else 0.0
        print("    %5d/%d games  %.1f games/s  %.0f min in, ~%.0f min left"
              % (n, _TOTAL, rate, el / 60.0, left / 60.0), flush=True)


def _claim_game():
    """Take one game off the shared pile; False when the batch is done.

    A worker's task size is a starting share, not a quota: whoever finishes early keeps
    claiming, so a batch ends when the *games* run out rather than when the unluckiest
    worker finishes its slice. Game length is not a per-worker constant, and in iteration
    0 it is not even close -- each worker seeds torch with its own seed *above*
    `MinihouseNet()`, so it holds a different random network, and those play games of
    visibly different lengths. zero2's first iteration measured 46.6 plies mean against
    73.1 (0.3% vs 5.1% of games hitting the 200-ply limit) at the same plies/s, which is
    a 1.6x spread in games per hour and left two of eight cores idle for its last 40
    minutes. From iteration 1 on every worker loads the same checkpoint and the spread is
    only sampling noise, but it never goes to zero.

    The cost is exact reproducibility of a batch: each worker's games still come from its
    own seeded stream, but how many it plays now depends on timing.
    """
    with _CLAIM.get_lock():
        if _CLAIM.value <= 0:
            return False
        _CLAIM.value -= 1
        return True


def _worker(task):
    (wid, out_dir, ckpt, sims, batch, alpha, eps, temp_plies, seed, device,
     opening_plies, full_sims, full_frac, concurrent, amp, channels, blocks, arch,
     max_opening_eval) = task
    import torch
    import minichess_engine as rs
    from nn import mcts
    from nn.model import MinihouseNet, load_checkpoint

    if max_opening_eval > 0:
        rs.set_search_knobs({"use_book": False})

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    if ckpt:
        net, _meta = load_checkpoint(ckpt, device=device)
    else:
        # Iteration 0 of a zero run: the weights are random and that is the point.
        net = MinihouseNet(channels=channels, blocks=blocks, arch=arch).to(device)
    evaluator = mcts.Evaluator(net, device, amp=amp)

    shard = os.path.join(out_dir, "shard_%04d.jsonl" % wid)
    state = {"written": 0, "plies": 0, "played": 0, "targets": 0}
    wins = {"w": 0, "b": 0, "d": 0}
    # How decided the search was, summed over positions. Free: the visit distribution is
    # already computed for the policy target, and this is the one number that says
    # whether the simulation budget is the binding constraint -- an undecided search
    # trains the network to be undecided. See `generate` for how it is read.
    sharp = {"maxp": 0.0, "entropy": 0.0, "uniform": 0.0}
    started = time.time()
    with open(shard, "w") as fh:
        def record_game(recs, res):
            state["played"] += 1
            for rec in recs:
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
            state["written"] += len(recs)
            state["plies"] += len(recs)
            for rec in recs:
                # Sharpness is a property of the policy targets, so a value-only record
                # (empty `visits`) counts for none of it.
                ps = np.array([p for _, p in rec["visits"]], dtype=np.float64)
                if ps.size:
                    state["targets"] += 1
                    sharp["maxp"] += float(ps.max())
                    sharp["entropy"] += float(-(ps * np.log(ps)).sum())
                    sharp["uniform"] += float(np.log(max(1, rec["n_legal"])))
            wins["w" if res > 0 else "b" if res < 0 else "d"] += 1
            _record_done()

        if concurrent > 1:
            play_games_batched(
                evaluator, rs, rng, _claim_game, record_game, concurrent,
                sims, batch, alpha, eps, temp_plies,
                opening_plies=opening_plies, full_sims=full_sims, full_frac=full_frac,
                max_opening_eval=max_opening_eval,
            )
        else:
            while _claim_game():
                recs, res = play_game(evaluator, rs, rng, sims, batch, alpha, eps, temp_plies,
                                      opening_plies, full_sims, full_frac,
                                      max_opening_eval=max_opening_eval)
                record_game(recs, res)
    return {"worker": wid, "games": state["played"], "records": state["written"],
            "plies": state["plies"], "targets": state["targets"], "wins": wins,
            "sharp": sharp, "seconds": time.time() - started}


def generate(name, games, workers, ckpt, sims, batch, alpha, eps, temp_plies, seed, device,
             progress_every=PROGRESS_EVERY, opening_plies=OPENING_PLIES,
             full_sims=0, full_frac=0.0, concurrent=DEFAULT_CONCURRENT, amp=False,
             channels=64, blocks=6, arch="v1", max_opening_eval=0):
    out_dir = paths.subdir("selfplay", name)
    # The even split only decides how many workers are worth starting -- each one then
    # claims games from a shared pile (`_claim_game`) rather than owning a slice, so a
    # fast worker absorbs a slow one's remainder instead of finishing early and idling.
    per = [games // workers + (1 if i < games % workers else 0) for i in range(workers)]
    tasks = [(i, out_dir, ckpt, sims, batch, alpha, eps, temp_plies, seed + i * 7919, device,
              opening_plies, full_sims, full_frac, concurrent, amp, channels, blocks, arch,
              max_opening_eval)
             for i in range(workers) if per[i] > 0]

    started = time.time()
    ctx = mp.get_context("spawn")
    remaining = ctx.Value("i", games)
    finished = ctx.Value("i", 0)
    with ctx.Pool(len(tasks), initializer=_init_pool,
                  initargs=(remaining, finished, games, started, progress_every)) as pool:
        stats = pool.map(_worker, tasks)

    elapsed = time.time() - started
    tot_games = sum(s["games"] for s in stats)
    tot_recs = sum(s["records"] for s in stats)
    wins = {"w": 0, "b": 0, "d": 0}
    for s in stats:
        for k in wins:
            wins[k] += s["wins"][k]
    tot_targets = sum(s["targets"] for s in stats)
    print("self-play %s: %d games, %d records in %.1fs (%.1f games/s, %.0f plies/s)"
          % (name, tot_games, tot_recs, elapsed, tot_games / elapsed, tot_recs / elapsed))
    if full_sims > 0:
        print("  playout cap: %d of %d records carry a policy target (%.0f%%, from %d-sim "
              "searches; the rest are value-only from %d-sim ones)"
              % (tot_targets, tot_recs, 100.0 * tot_targets / max(1, tot_recs),
                 full_sims, sims))
    print("  W %d  B %d  draw %d   mean game %.1f plies"
          % (wins["w"], wins["b"], wins["d"], tot_recs / max(1, tot_games)))

    # The search's own verdict on its budget. `ratio` is the visit distribution's entropy
    # as a fraction of a uniform choice among the legal moves: 1.0 means the search ended
    # no more decided than a coin toss over everything legal, and the policy target it
    # writes says nothing. Run zero1 sat near the top of that range at 400 simulations,
    # which is what identified the budget rather than the training as the constraint.
    sharp = {k: sum(s["sharp"][k] for s in stats) for k in ("maxp", "entropy", "uniform")}
    ratio = sharp["entropy"] / sharp["uniform"] if sharp["uniform"] else 0.0
    print("  search sharpness: max-prob %.3f, entropy %.2f of uniform %.2f (%.0f%%)"
          % (sharp["maxp"] / max(1, tot_targets), sharp["entropy"] / max(1, tot_targets),
             sharp["uniform"] / max(1, tot_targets), 100 * ratio))

    # The marker is the difference between "this iteration's games are on disk" and
    # "some of this iteration's games are on disk". Without it an interrupted self-play
    # leaves a directory that a resume cannot tell from a finished one, and trains the
    # next network on whatever fraction happened to be written. `load_records` reads
    # *.jsonl, so the marker is invisible to it.
    with open(os.path.join(out_dir, COMPLETE), "w") as fh:
        fh.write("%d games, %d records, %.1fs\n" % (tot_games, tot_recs, elapsed))

    return {"dir": out_dir, "games": tot_games, "records": tot_recs,
            "targets": tot_targets, "seconds": elapsed, "wins": wins,
            "max_prob": sharp["maxp"] / max(1, tot_recs), "entropy_ratio": ratio}


def load_records(name):
    """Every self-play record under a run directory."""
    out = []
    d = paths.subdir("selfplay", name, create=False)
    for fname in sorted(os.listdir(d)):
        if not fname.endswith(".jsonl"):
            continue
        with open(os.path.join(d, fname)) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    return out


def main():
    ap = argparse.ArgumentParser(description="Tabula rasa MCTS self-play.")
    ap.add_argument("--name", default="iter000")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--checkpoint", default=None, help="omit for random init (iteration 0)")
    ap.add_argument("--sims", type=int, default=DEFAULT_SIMS)
    ap.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--concurrent-games", type=int, default=DEFAULT_CONCURRENT,
                    help="games held in flight per worker for cross-game GPU batching "
                         "(use with a small --batch like 4-8 to avoid virtual-loss dilution)")
    ap.add_argument("--amp", action="store_true", help="use BF16 autocast on CUDA")
    ap.add_argument("--alpha", type=float, default=DIRICHLET_ALPHA)
    ap.add_argument("--eps", type=float, default=DIRICHLET_EPS)
    ap.add_argument("--temp-plies", type=int, default=TEMP_PLIES)
    ap.add_argument("--opening-plies", type=int, default=OPENING_PLIES,
                    help="play 0..N uniformly random legal moves before the game; "
                         "0 keeps every game starting from the initial position")
    ap.add_argument("--max-opening-eval", type=int, default=0,
                    help="reject random opening prefixes whose depth-2 eval exceeds this "
                         "many cp in magnitude (0 = unfiltered)")
    ap.add_argument("--full-sims", type=int, default=0,
                    help="playout cap randomization: search this many sims on a fraction "
                         "of the moves and record a policy target only from those; "
                         "0 searches every move at --sims and records every target")
    ap.add_argument("--full-frac", type=float, default=0.25,
                    help="the fraction of moves that get the full search")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--progress-every", type=int, default=PROGRESS_EVERY,
                    help="games between progress lines; 0 silences them")
    args = ap.parse_args()
    generate(args.name, args.games, args.workers, args.checkpoint, args.sims,
             args.batch, args.alpha, args.eps, args.temp_plies, args.seed, args.device,
             progress_every=args.progress_every, opening_plies=args.opening_plies,
             full_sims=args.full_sims, full_frac=args.full_frac,
             concurrent=args.concurrent_games, amp=args.amp,
             max_opening_eval=args.max_opening_eval)


if __name__ == "__main__":
    main()
