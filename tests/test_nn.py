#!/usr/bin/env python3
"""Minihouse Zero: the plumbing between the engine, the tensors and the network.

**Everything that needs torch skips without it.** requirements-nn.txt is optional and
the GUI, the bot and the book must never depend on it, so a plain `pytest tests/ -q` on
requirements.txt alone has to stay green. The engine-side tests below run either way.

The encoding itself is fuzzed in tests/test_encoding.py. What is checked here is the
layer above it, where the two classic silent failures live:

  * the policy head's flatten not landing on the action index, so the network trains a
    permuted move distribution and never says so;
  * a record that does not rebuild into the position it was generated from, so training
    inputs and play-time inputs differ systematically.
"""
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import minichess_engine as rs

torch = pytest.importorskip("torch", reason="requirements-nn.txt is optional")
np = pytest.importorskip("numpy")

from nn import features, paths, teacher
from nn.model import (MinihouseNet, load_checkpoint, masked_log_softmax,
                      parameter_count, save_checkpoint)

@pytest.fixture(autouse=True)
def _restore_search_knobs():
    yield
    rs.reset_search_knobs()

def a_position(plies=20, seed=3):
    import random
    rng = random.Random(seed)
    rs.set_search_knobs({"use_book": False})
    gs = rs.GameState()
    gs.setup_initial_board()
    for _ in range(plies):
        moves = gs.get_all_legal_moves()
        if not moves or gs.is_terminal_draw():
            break
        gs.make_ai_move(rng.choice(moves))
    return gs

def test_features_match_the_engine():
    gs = a_position()
    x = features.encode(gs)
    assert x.shape == (rs.ENCODE_PLANES, rs.BOARD_SIZE, rs.BOARD_SIZE)
    assert x.dtype == np.float32
    assert x.reshape(-1).tolist() == rs.encode_position(gs), "the reshape reordered the planes"

def test_legal_mask_agrees_with_the_engine():
    gs = a_position()
    mask = features.legal_mask(gs)
    assert mask.shape == (rs.ACTION_SPACE,)
    assert mask.sum() == len(gs.get_all_legal_moves())
    assert set(np.flatnonzero(mask)) == set(rs.legal_action_indices(gs))

def test_ragged_masks_rebuild_the_dense_slab():
    states = [a_position(p, seed=p) for p in (4, 12, 30)]
    ragged = [features.legal_indices(g) for g in states]
    dense = features.masks_from_ragged(ragged)
    assert dense.shape == (3, rs.ACTION_SPACE)
    for i, g in enumerate(states):
        assert set(np.flatnonzero(dense[i])) == set(rs.legal_action_indices(g))

def test_policy_flatten_lands_on_the_action_index():
    """The single assumption the whole policy head rests on.

    The head is a 1x1 conv to 61 planes and `flatten(1)`; the action index is
    `plane * 36 + r * 6 + f`. If those two ever disagree the network trains a permuted
    move distribution and every downstream metric still looks plausible.
    """
    board = rs.BOARD_SIZE
    for plane, r, f in [(0, 0, 0), (7, 3, 2), (40, 5, 5), (57, 2, 4), (60, 5, 5)]:
        raw = torch.zeros(1, rs.ACTION_PLANES, board, board)
        raw[0, plane, r, f] = 1.0
        flat = raw.flatten(1)
        assert flat.argmax().item() == plane * board * board + r * board + f

def test_network_shapes_and_size():
    net = MinihouseNet()
    assert net.policy.out_channels == rs.ACTION_PLANES
    assert 300_000 < parameter_count(net) < 800_000, "trunk drifted off ~0.5M parameters"

    x = torch.randn(3, rs.ENCODE_PLANES, rs.BOARD_SIZE, rs.BOARD_SIZE)
    logits, value = net(x)
    assert logits.shape == (3, rs.ACTION_SPACE)
    assert value.shape == (3,)
    assert torch.all(value.abs() <= 1.0), "value head must be a tanh"

def test_masking_leaves_only_legal_actions():
    gs = a_position()
    net = MinihouseNet().eval()
    x = torch.from_numpy(features.encode(gs)).unsqueeze(0)
    with torch.no_grad():
        logits, _ = net(x)
    mask = torch.from_numpy(features.legal_mask(gs)).unsqueeze(0)

    logp = masked_log_softmax(logits, mask)
    probs = logp.exp()
    assert pytest.approx(1.0, abs=1e-4) == probs.sum().item()
    assert probs[~mask].sum().item() < 1e-6, "probability leaked onto illegal actions"

    best = int(logp.argmax(-1).item())
    assert best in rs.legal_action_indices(gs)
    assert rs.action_index_to_move(gs, best) in gs.get_all_legal_moves()

def test_checkpoints_carry_their_encoding():
    net = MinihouseNet(channels=16, blocks=1)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "c.pt")
        save_checkpoint(path, net, {"note": "test"})
        back, meta = load_checkpoint(path)
        assert meta["note"] == "test"
        assert back.config() == net.config()

        x = torch.randn(2, rs.ENCODE_PLANES, rs.BOARD_SIZE, rs.BOARD_SIZE)
        net.eval(); back.eval()
        with torch.no_grad():
            assert torch.allclose(net(x)[0], back(x)[0], atol=1e-6)

        # A plane-layout change must fail at load, not play nonsense.
        payload = torch.load(path, weights_only=False)
        payload["encoding"]["action_space"] += 1
        torch.save(payload, path)
        with pytest.raises(ValueError, match="different encoding"):
            load_checkpoint(path)

def test_value_target_follows_the_side_to_move():
    """Scores are white-relative everywhere; the network is canonicalised to the mover.

    A sign error here is invisible in the loss curve -- it trains happily to a value head
    that is confidently backwards.
    """
    assert teacher.value_target(400, "w") == pytest.approx(-teacher.value_target(400, "b"))
    assert teacher.value_target(400, "w") > 0
    assert teacher.value_target(400, "b") < 0
    assert teacher.value_target(0, "w") == 0.0
    assert teacher.value_target(10**6, "w") == 1.0
    assert teacher.value_target(10**6, "b") == -1.0

def test_records_rebuild_into_the_position_they_came_from():
    """`restore` is the inverse of the record, and the generator asserts it per position.

    A FEN carries no `ply` and no repetition count, so getting this wrong makes the
    progress and repetition planes read one way in training and another in play.
    """
    for plies in (5, 23, 41):
        gs = a_position(plies, seed=plies)
        record = {
            "fen": rs.to_fen(gs),
            "ply": int(gs.ply),
            "ply_limit": int(gs.ply_limit),
            "reps": int(gs.repetition_count()),
        }
        rebuilt = teacher.restore(record)
        assert rs.encode_position(rebuilt) == rs.encode_position(gs)

def test_repetition_planes_survive_the_round_trip():
    gs = rs.GameState()
    gs.setup_initial_board()
    for m in [((5, 0), (4, 1), None), ((0, 5), (1, 4), None),
              ((4, 1), (5, 0), None), ((1, 4), (0, 5), None)]:
        gs.make_ai_move(m)
    assert gs.repetition_count() >= 2, "the shuffle should have repeated the position"

    record = {"fen": rs.to_fen(gs), "ply": int(gs.ply),
              "ply_limit": int(gs.ply_limit), "reps": int(gs.repetition_count())}
    assert rs.encode_position(teacher.restore(record)) == rs.encode_position(gs)

def test_data_never_lands_in_the_repo():
    """book.db is in the repo root and test_nightly.py drops its tables. Nothing this
    project generates may share that directory -- see tests/cache_isolation.py."""
    with tempfile.TemporaryDirectory() as tmp:
        os.environ[paths.ENV_VAR] = tmp
        try:
            assert paths.data_root() == os.path.abspath(tmp)
            assert paths.teacher_dir("x").startswith(os.path.abspath(tmp))
            assert paths.checkpoint_dir("y").startswith(os.path.abspath(tmp))
        finally:
            del os.environ[paths.ENV_VAR]

    assert os.path.abspath(paths.data_root()) != paths.repo_root()
    assert not paths.data_root().startswith(paths.repo_root() + os.sep)

def test_action_mirror_is_an_involution():
    from nn import symmetry
    perm = symmetry.ACTION_MIRROR
    assert perm.shape == (rs.ACTION_SPACE,)
    assert np.array_equal(perm[perm], np.arange(rs.ACTION_SPACE)), "mirroring twice must be identity"

def test_mirroring_agrees_with_the_engine():
    """The symmetry argument in nn/symmetry.py, checked against the move generator.

    For a position and its file mirror: the encoders must agree up to a flip of the file
    axis, and the legal action sets must agree up to the index permutation. Either half
    being wrong makes the augmentation teach the network moves that are not there.
    """
    from nn import symmetry

    for plies in (3, 11, 24, 47):
        gs = a_position(plies, seed=plies * 5)
        if len(gs.get_all_legal_moves()) < 2:
            continue
        mirrored = symmetry.mirror_gamestate(gs)

        assert set(mirrored.get_all_legal_moves()) == {
            symmetry.mirror_move(m) for m in gs.get_all_legal_moves()
        }, "the mirrored position has a different legal move set"

        assert np.array_equal(features.encode(mirrored),
                              symmetry.mirror_planes(features.encode(gs))), \
            "mirroring the planes is not the same as mirroring the board"

        assert set(symmetry.mirror_actions(features.legal_indices(gs)).tolist()) == \
            set(rs.legal_action_indices(mirrored)), \
            "the action permutation disagrees with the mirrored position's legal set"

def test_mirroring_holds_for_black_to_move():
    """One permutation serves both colours only because the 180 degree canonical
    rotation and the file reflection commute. Black is where that would break."""
    from nn import symmetry

    for plies in (5, 13, 29):
        gs = a_position(plies, seed=plies)
        if gs.current_turn != "b":
            gs.make_ai_move(gs.get_all_legal_moves()[0])
        if gs.current_turn != "b" or len(gs.get_all_legal_moves()) < 2:
            continue
        mirrored = symmetry.mirror_gamestate(gs)
        assert np.array_equal(features.encode(mirrored),
                              symmetry.mirror_planes(features.encode(gs)))
        assert set(symmetry.mirror_actions(features.legal_indices(gs)).tolist()) == \
            set(rs.legal_action_indices(mirrored))

def test_augmented_batches_stay_legal():
    """The end-to-end property: after augmentation, every policy target is still inside
    its own legal mask. A permutation applied to one and not the other passes every
    shape check and silently trains on moves the position does not have."""
    from nn import dataset, symmetry

    n = 64
    states = [a_position(p % 40 + 2, seed=p) for p in range(n)]
    states = [g for g in states if len(g.get_all_legal_moves()) >= 2]
    x = np.stack([features.encode(g) for g in states])
    legal = [features.legal_indices(g) for g in states]
    policy = np.array([int(l[0]) for l in legal], dtype=np.int64)
    value = np.zeros(len(states), dtype=np.float32)

    split = dataset.Split(x, policy, value, legal)
    rng = np.random.default_rng(0)
    seen_any = False
    for bx, bp, bv, bmask in split.batches(16, rng=rng, augment=True):
        assert bx.shape[1:] == features.INPUT_SHAPE
        for i in range(len(bp)):
            assert bmask[i, bp[i]], "a policy target fell outside its own legal mask"
        seen_any = True
    assert seen_any

def test_the_front_ends_do_not_import_torch():
    """The whole reason the NN deps live in the same venv (docs/ZERO.md).

    Isolation here is import discipline, not a second interpreter, so it has to be
    checked rather than assumed. Run in a subprocess: torch is already imported in this
    one by the tests above, so an in-process check would prove nothing.
    """
    import subprocess
    probe = (
        "import sys; sys.path.insert(0, %r);"
        "import ai, settings, thread_utils;"
        "from nn import backend;"
        "print('torch' in sys.modules)" % os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("False"), (
        "importing the GUI's modules pulled torch in:\n%s" % out.stdout)

def test_engine_setting_is_validated():
    import settings
    assert settings.DEFAULTS["engine"] == "alphabeta", "the search stays the default"
    assert settings.DEFAULTS["hint_engine"] == "alphabeta"
    assert set(settings.ENGINE_CHOICES) == {"alphabeta", "network"}
    for choice in settings.ENGINE_CHOICES:
        assert choice in settings.ENGINE_LABELS


def test_find_checkpoint_defaults_to_strongest_milestone():
    """Without MINIZERO_CHECKPOINT, the backend picks the highest-version tracked
    milestone under weights/ (currently v0.5), rather than an older bootstrap net."""
    from nn import backend
    old = os.environ.pop(backend.ENV_CHECKPOINT, None)
    try:
        chosen = backend.find_checkpoint()
        assert chosen is not None and os.path.exists(chosen)
        assert "v0.5-fewer-sims-beats-record" in chosen
    finally:
        if old is not None:
            os.environ[backend.ENV_CHECKPOINT] = old

def test_the_network_budget_ladder_matches_the_backend():
    """The GUI's default has to be a rung of its own ladder, or `load()` silently
    rewrites the user's setting; and it has to be the budget the backend would pick on
    its own, or "the setting the user sees is the one that runs" (docs/GUI.md) is false
    for anyone who never touches the stepper."""
    import settings
    from nn import backend

    assert settings.DEFAULTS["net_seconds"] in settings.NET_TIME_CHOICES
    assert settings.DEFAULTS["net_seconds"] == backend.DEFAULT_THINK_SECONDS
    assert settings.NET_TIME_CHOICES == sorted(settings.NET_TIME_CHOICES)
    for rung in settings.NET_TIME_CHOICES:
        assert settings.net_time_label(rung), "rung %s has no cost label" % rung
    assert settings.load()["net_seconds"] in settings.NET_TIME_CHOICES

def test_backend_reports_why_it_is_unavailable():
    """A missing checkpoint must be a toast, not a traceback in the UI thread."""
    from nn import backend
    old = os.environ.get(backend.ENV_CHECKPOINT)
    os.environ[backend.ENV_CHECKPOINT] = "/nonexistent/checkpoint.pt"
    try:
        assert not backend.available()
        assert "checkpoint" in backend.unavailable_reason()
    finally:
        if old is None:
            del os.environ[backend.ENV_CHECKPOINT]
        else:
            os.environ[backend.ENV_CHECKPOINT] = old

def _python_state(fen):
    """A `gamestate.GameState` holding what a FEN says. `ai.from_fen` returns the *Rust*
    state, and the GUI's engines are handed the Python one."""
    import ai
    from gamestate import GameState

    parsed = ai.from_fen(fen)
    gs = GameState()
    gs.board = [list(row) for row in parsed.board]
    gs.current_turn = parsed.current_turn
    gs.hands = {color: dict(hand) for color, hand in parsed.hands.items()}
    gs.promoted_pieces = set(tuple(square) for square in parsed.promoted_pieces)
    gs.find_kings()
    gs._all_legal_moves_cache = None
    return gs

def test_backend_plays_a_legal_move_with_a_white_relative_score():
    """The contract the GUI depends on: same shape as ai.find_best_move_with_score."""
    from gamestate import GameState
    from nn import backend

    if not backend.available():
        pytest.skip("no trained checkpoint on this machine")

    gs = GameState()
    gs.setup_initial_board()
    move, score = backend.find_best_move_with_score(gs, seconds=0.2)
    assert move in gs.get_all_legal_moves()
    assert isinstance(score, float)

    # Scores are white-relative everywhere (CLAUDE.md), so the same position evaluated
    # with Black to move must not silently flip meaning.
    gs.make_move(move, False)
    gs.check_game_over()
    move_b, score_b = backend.find_best_move_with_score(gs, seconds=0.2)
    assert move_b in gs.get_all_legal_moves()
    assert isinstance(score_b, float)

def test_backend_searches_rather_than_playing_the_raw_policy():
    """The move must come from a tree, not from one forward pass.

    A backend that quietly fell back to a policy argmax would still return a legal move
    and a plausible score -- the failure this project cares about most, since the same
    weights score 0.185 against depth-2 as an argmax and 0.833 with 800 simulations
    (docs/ZERO.md). The evidence a search happened is the simulation count, and that a
    longer budget buys more of them.
    """
    from gamestate import GameState
    from nn import backend

    if not backend.available():
        pytest.skip("no trained checkpoint on this machine")

    gs = GameState()
    gs.setup_initial_board()

    backend.find_best_move_with_score(gs, seconds=0.05)   # pay the first-load cost here
    backend.find_best_move_with_score(gs, seconds=0.1)
    few, _ = backend.last_search_stats()
    backend.find_best_move_with_score(gs, seconds=0.5)
    many, _ = backend.last_search_stats()

    assert few > 1, "no simulations ran -- this is the raw policy, not a search"
    assert many > few, ("a 5x budget bought no extra simulations (%d then %d)"
                        % (few, many))

def test_the_network_score_is_white_relative_on_both_sides():
    """Positive favours White whichever side is to move (CLAUDE.md).

    MCTS values are in the frame of the side to move at each node, so the root's value
    has to be flipped for Black -- and a missing flip is invisible in ordinary play,
    where scores near zero look reasonable either way. These two positions are the same
    position rotated 180 degrees with the colours swapped: one is mate in one for White,
    the other mate in one for Black. The scores must be opposite, and the moves mirrored.
    """
    from nn import backend

    if not backend.available():
        pytest.skip("no trained checkpoint on this machine")

    # `k5/6/1K4/6/6/5R w` is tests/test_mcts.py's MATE_IN_ONE; the second is its mirror.
    white = _python_state("k5/6/1K4/6/6/5R w")
    black = _python_state("r5/6/6/4k1/6/5K b")

    white_move, white_score = backend.find_best_move_with_score(white, seconds=0.2)
    black_move, black_score = backend.find_best_move_with_score(black, seconds=0.2)

    assert white_move in white.get_all_legal_moves()
    assert black_move in black.get_all_legal_moves()
    assert white_score > 0, "a mate for White read %.1f" % white_score
    assert black_score < 0, "a mate for Black read %.1f" % black_score

    def mirror(square):
        return (5 - square[0], 5 - square[1])

    assert (mirror(black_move[0]), mirror(black_move[1])) == (white_move[0], white_move[1]), (
        "the mirrored position was not answered with the mirrored move")


def test_backend_find_top_moves_returns_ranked_legal_moves():
    """NN hints pull top-K ranked moves directly from one MCTS search, with white-relative
    centipawn scores calibrated for self-play outcome heads as well as teacher nets."""
    from gamestate import GameState
    from nn import backend

    if not backend.available():
        pytest.skip("no trained checkpoint on this machine")

    gs = GameState()
    gs.setup_initial_board()
    legal = set(gs.get_all_legal_moves())

    ranked = backend.find_top_moves(gs, top_n=3, seconds=0.25)
    assert 1 <= len(ranked) <= 3
    moves = [m for m, _ in ranked]
    assert len(set(moves)) == len(moves), "ranked hints contained duplicate moves"
    for move, score in ranked:
        assert move in legal
        assert score is None or isinstance(score, float)

    # Proven mate in one on both colours must rank the mating move first with a real
    # white-relative score (not collapsed to +-0.01 by a 1.0 self-play value_scale).
    white = _python_state("k5/6/1K4/6/6/5R w")
    black = _python_state("r5/6/6/4k1/6/5K b")
    w_ranked = backend.find_top_moves(white, top_n=4, seconds=0.2)
    b_ranked = backend.find_top_moves(black, top_n=4, seconds=0.2)
    assert len(w_ranked) == 4 and w_ranked[0][1] > 100.0
    assert len(b_ranked) == 4 and b_ranked[0][1] < -100.0
    assert len({m for m, _ in w_ranked}) == 4

    # Sharp-prior position (1. b1b6): must not abort at ~69 sims with only 1 line.
    sharp = _python_state("1Rbnrk/5p/6/6/P5/K1NB2[] b")
    sharp_ranked = backend.find_top_moves(sharp, top_n=4, seconds=0.5)
    sims, _ = backend.last_search_stats()
    assert len(sharp_ranked) == 4
    assert len({m for m, _ in sharp_ranked}) == 4
    assert all(m in set(sharp.get_all_legal_moves()) for m, _ in sharp_ranked)
    assert sims > 500, f"sharp-prior position aborted too early ({sims} sims)"


# ---------------------------------------------------------------------------
# Playout cap randomization: a cheap search leaves a value-only record, a full one leaves
# the policy target, and the trainer averages the policy loss over the targets it has.

def _tiny_game(full_sims, full_frac, seed=5):
    from nn import mcts, selfplay
    torch.manual_seed(seed)
    net = MinihouseNet(channels=8, blocks=1)
    ev = mcts.Evaluator(net, "cpu")
    rng = np.random.default_rng(seed)
    rs.set_search_knobs({"use_book": False})
    recs, _res = selfplay.play_game(ev, rs, rng, sims=4, batch=4, alpha=0.3, eps=0.25,
                                    temp_plies=4, opening_plies=0,
                                    full_sims=full_sims, full_frac=full_frac)
    return recs


def test_playout_cap_writes_targets_only_from_full_searches():
    recs = _tiny_game(full_sims=8, full_frac=0.5)
    assert len(recs) > 10
    with_target = [r for r in recs if r["visits"]]
    value_only = [r for r in recs if not r["visits"]]
    assert with_target and value_only, "half the moves should be full searches, half cheap"
    assert all("z" in r and r["z"] in (-1.0, 0.0, 1.0) for r in recs), \
        "every record, value-only included, is labelled by the game result"
    for r in with_target:
        gs = teacher.restore(r)
        legal = set(rs.legal_action_indices(gs))
        assert all(a in legal for a, _ in r["visits"])
        assert abs(sum(p for _, p in r["visits"]) - 1.0) < 1e-6
    for r in value_only:
        teacher.restore(r)  # a value-only record still rebuilds its position

    plain = _tiny_game(full_sims=0, full_frac=0.5)
    # `all()` of an empty game is True, which is how a plain loop that played no moves at
    # all once passed this test: the game has to exist before its targets are counted.
    assert len(plain) > 10, "full_sims=0 is the plain loop and must still play a game"
    assert all(r["visits"] for r in plain), \
        "full_sims=0 is the plain loop: every move is a full search at --sims"
    assert not any(r["visits"] for r in _tiny_game(full_sims=8, full_frac=0.0)), \
        "full_frac=0 leaves no policy targets at all"


def test_trainer_averages_policy_loss_over_the_targets_it_has():
    from nn import train_zero
    recs = _tiny_game(full_sims=8, full_frac=0.5)
    n_pol = sum(1 for r in recs if r["visits"])
    seen = []
    with tempfile.TemporaryDirectory() as d:
        _net, hist = train_zero.run(
            recs, os.path.join(d, "t.pt"), epochs=1, batch=16, lr=1e-3, weight_decay=0.0,
            value_weight=1.0, device="cpu", seed=0, channels=8, blocks=1, log=seen.append)
    assert any("%d with a policy target" % n_pol in s for s in seen)
    assert np.isfinite(hist[0]["policy_loss"]) and hist[0]["policy_loss"] > 0
    # A masked log-softmax over ~20 legal moves is at most log(2196) per row; averaging
    # over the value-only rows too would have pulled the number below what one target
    # can produce, so it has to sit in the range of a real cross-entropy.
    assert 0.5 < hist[0]["policy_loss"] < 8.0

    only_value = _tiny_game(full_sims=8, full_frac=0.0)
    with tempfile.TemporaryDirectory() as d:
        _net, hist = train_zero.run(
            only_value, os.path.join(d, "t.pt"), epochs=1, batch=16, lr=1e-3,
            weight_decay=0.0, value_weight=1.0, device="cpu", seed=0, channels=8, blocks=1,
            log=lambda s: None)
    assert hist[0]["policy_loss"] == 0.0 and np.isfinite(hist[0]["value_loss"])


def test_target_temperature_softens_and_leaves_one_alone():
    from nn import train_zero
    p = [np.array([0.7, 0.2, 0.1], dtype=np.float32), np.array([], dtype=np.float32)]
    assert train_zero.soften(p, 1.0) is p, "T=1 must be the untouched targets"
    q = train_zero.soften(p, 2.0)
    assert q[1].size == 0, "a value-only record stays value-only"
    assert abs(float(q[0].sum()) - 1.0) < 1e-6
    ent = lambda v: float(-(v * np.log(v)).sum())
    assert ent(q[0]) > ent(p[0]), "T > 1 flattens the target"
    assert np.argsort(q[0]).tolist() == np.argsort(p[0]).tolist(), "the order is kept"
    assert np.allclose(train_zero.soften([p[0]], 0.5)[0], (p[0] ** 2) / (p[0] ** 2).sum())


# ---------------------------------------------------------------------------
# V2 architecture (SE + 2-conv policy + WDL value), zero-loop symmetry,
# persistent optimizer state, and cross-game batched self-play.

def test_model_v2_shapes_wdl_and_checkpoint_roundtrip():
    net = MinihouseNet(channels=32, blocks=2, arch="v2")
    assert net.has_wdl
    x = torch.randn(4, rs.ENCODE_PLANES, rs.BOARD_SIZE, rs.BOARD_SIZE)
    logits, val, wdl = net.forward_train(x)
    assert logits.shape == (4, rs.ACTION_SPACE)
    assert val.shape == (4,)
    assert wdl.shape == (4, 3)
    assert torch.all(val.abs() <= 1.0 + 1e-6)
    # Inference forward() matches forward_train() expected value.
    logits2, val2 = net(x)
    assert torch.allclose(logits, logits2, atol=1e-6)
    assert torch.allclose(val, val2, atol=1e-6)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "v2.pt")
        save_checkpoint(path, net, {"note": "v2"})
        payload = torch.load(path, weights_only=False)
        assert payload["format"] == 2
        back, meta = load_checkpoint(path)
        assert back.arch == "v2" and back.has_wdl
        assert back.config() == net.config()
        assert meta["note"] == "v2"
        net.eval(); back.eval()
        with torch.no_grad():
            assert torch.allclose(net(x)[0], back(x)[0], atol=1e-6)
            assert torch.allclose(net(x)[1], back(x)[1], atol=1e-6)


def test_train_zero_v2_symmetry_optimizer_persistence_and_q_blending():
    from nn import train_zero
    recs = _tiny_game(full_sims=0, full_frac=0.0, seed=11)
    assert all("q" in r for r in recs), "self-play records must carry root q"

    with tempfile.TemporaryDirectory() as d:
        ckpt1 = os.path.join(d, "iter000.pt")
        ckpt2 = os.path.join(d, "iter001.pt")
        opt_path = os.path.join(d, "optimizer.pt")
        net1, hist1 = train_zero.run(
            recs, ckpt1, epochs=2, batch=16, lr=1e-3, weight_decay=1e-4,
            value_weight=1.0, device="cpu", seed=0, channels=16, blocks=1,
            arch="v2", augment=True, opt_state_path=opt_path, q_weight=0.25,
            log=lambda s: None)
        assert net1.arch == "v2"
        assert os.path.exists(opt_path), "optimizer state must be saved"
        assert np.isfinite(hist1[-1]["policy_loss"]) and np.isfinite(hist1[-1]["value_loss"])

        logs = []
        net2, hist2 = train_zero.run(
            recs, ckpt2, epochs=1, batch=16, lr=5e-4, weight_decay=1e-4,
            value_weight=1.0, device="cpu", seed=1, channels=16, blocks=1,
            init_from=ckpt1, augment=True, opt_state_path=opt_path, q_weight=0.25,
            log=logs.append)
        assert any("restored optimizer state" in s for s in logs)
        assert net2.arch == "v2"
        assert np.isfinite(hist2[-1]["policy_loss"]) and np.isfinite(hist2[-1]["value_loss"])


def test_cross_game_batched_selfplay_produces_valid_records():
    from nn import mcts, selfplay
    torch.manual_seed(7)
    net = MinihouseNet(channels=8, blocks=1, arch="v2")
    ev = mcts.Evaluator(net, "cpu")
    rng = np.random.default_rng(7)
    rs.set_search_knobs({"use_book": False})

    remaining = [6]
    finished = []

    def claim():
        if remaining[0] <= 0:
            return False
        remaining[0] -= 1
        return True

    def on_done(recs, res):
        finished.append((recs, res))

    selfplay.play_games_batched(
        ev, rs, rng, claim, on_done, concurrent=3,
        sims=6, batch=2, alpha=0.5, eps=0.25, temp_plies=4, opening_plies=2)

    assert len(finished) == 6
    total_recs = 0
    for recs, res in finished:
        assert res in (-1.0, 0.0, 1.0)
        assert len(recs) > 0
        total_recs += len(recs)
        for r in recs:
            assert r["z"] in (-1.0, 0.0, 1.0)
            assert -1.0 <= r["q"] <= 1.0
            gs = teacher.restore(r)
            legal = set(rs.legal_action_indices(gs))
            assert r["visits"] and all(a in legal for a, _ in r["visits"])
            assert abs(sum(p for _, p in r["visits"]) - 1.0) < 1e-6
    # Cross-game batching should evaluate more than 1 leaf per GPU call on average.
    assert ev.positions / max(1, ev.calls) > 2.0, (
        "expected cross-game batching to pack leaves (%.2f pos/call)"
        % (ev.positions / max(1, ev.calls)))


def test_balanced_opening_filter_bounds_d2_eval():
    """Filtering random openings by `--max-opening-eval` rejects busted starts."""
    import random
    import ai
    from gamestate import GameState
    from nn import arena, selfplay

    rs.set_search_knobs({"use_book": False})
    rng = np.random.default_rng(123)
    for _ in range(10):
        gs = selfplay.opening_state(rs, rng, max_plies=6, max_eval=300, eval_depth=2)
        if gs.ply > 0:
            score = selfplay._quiet_depth_eval(rs, gs, depth=2)
            assert abs(score) <= 300, "self-play opening exceeded cap: %.0f" % score

    py_rng = random.Random(123)
    for _ in range(10):
        moves = arena.random_opening(py_rng, plies=6, max_eval=250, eval_depth=2)
        gs = GameState()
        gs.setup_initial_board()
        for mv in moves:
            gs.make_move(mv, False)
            if gs.needs_promotion_choice:
                gs.complete_promotion("R" if gs.current_turn == "w" else "r")
        score = arena._quiet_depth_eval(ai._sync_to_rust(gs), depth=2)
        assert abs(score) <= 250, "arena opening exceeded cap: %.0f" % score


def test_balanced_openings_suite_replays_cleanly():
    """Every opening in bench/balanced_openings.json replays legally to its recorded FEN."""
    import json
    import ai
    from gamestate import GameState
    from nn import arena

    suite_path = os.path.join(paths.repo_root(), "bench", "balanced_openings.json")
    if not os.path.exists(suite_path):
        pytest.skip("bench/balanced_openings.json not present")
    with open(suite_path) as fh:
        raw = json.load(fh)
    openings = arena.load_openings_file(suite_path)
    assert len(openings) == len(raw["openings"]) >= 500
    fens = set()
    for row, moves in zip(raw["openings"], openings):
        gs = GameState()
        gs.setup_initial_board()
        for mv in moves:
            assert mv in gs.get_all_legal_moves(), "illegal move %r in opening %s" % (mv, row["fen"])
            assert gs.make_move(mv, False)
            if gs.needs_promotion_choice:
                gs.complete_promotion(mv[2])
        fen = ai.to_fen(gs)
        assert fen == row["fen"]
        fens.add(fen)
    assert len(fens) == len(openings), "duplicate FENs in balanced_openings.json"


def test_arena_defaults_to_balanced_openings_suite():
    """`arena.run_match` uses `bench/balanced_openings.json` automatically unless opted out."""
    from nn import arena

    p1 = arena.RandomPlayer(seed=1)
    p2 = arena.RandomPlayer(seed=2)
    res_default = arena.run_match(p1, p2, games=4, seed=arena.DEFAULT_SEED,
                                  opening_plies=(2, 8), ply_cap=40, quiet=True)
    assert res_default["openings_source"] == "bench/balanced_openings.json"

    res_rand = arena.run_match(p1, p2, games=4, seed=arena.DEFAULT_SEED,
                               opening_plies=(2, 8), ply_cap=40, quiet=True,
                               random_openings=True)
    assert res_rand["openings_source"] == "random"
