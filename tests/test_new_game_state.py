#!/usr/bin/env python3
"""What a new game is allowed to inherit from the one before it.

"New game" in the GUI calls `GameState.setup_initial_board()` on the *existing*
object, not `__init__`, so every field that carries game state has to be reset
there by hand. `promoted_pieces` was not, and that is not a harmless omission:
promotion squares are the two back ranks, which is exactly where the starting
knight, rook and bishop stand. A pawn promoted on c1 in one game left `(5, 2)`
marked, and in the next game capturing White's untouched starting knight put a
*pawn* in Black's hand.

The scenario test below is that bug. The second test is the general form, so the
next field added to `__init__` and forgotten in `setup_initial_board` fails here
rather than in someone's game.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gamestate import GameState

# Deliberately survives a new game: these are user settings, not game state.
SETTINGS = {'white_ai_enabled', 'black_ai_enabled', 'ai_depth', 'show_hint', 'ply_limit'}


def _promote_a_pawn_on_the_back_rank(gs):
    """Play a real Black promotion onto (5, 2) — White's starting knight square."""
    gs.board = [
        ['.', '.', '.', '.', '.', 'k'],
        ['.', '.', '.', '.', '.', '.'],
        ['.', '.', '.', '.', '.', '.'],
        ['.', '.', '.', '.', '.', '.'],
        ['.', '.', 'p', '.', '.', '.'],
        ['K', '.', '.', '.', '.', '.'],
    ]
    gs.find_kings()
    gs.current_turn = 'b'
    assert gs.make_move(((4, 2), (5, 2), 'n'), is_check_game_over=False)
    assert (5, 2) in gs.promoted_pieces


def test_a_starting_knight_is_not_a_promoted_piece_after_a_new_game():
    gs = GameState()
    _promote_a_pawn_on_the_back_rank(gs)

    gs.setup_initial_board()

    assert gs.promoted_pieces == set(), "a new game inherited a promoted square"
    assert gs.board[5][2] == 'N'

    # Black takes that knight. In hand it must be a knight, never a pawn.
    gs.board[4][3] = 'n'
    gs.current_turn = 'b'
    assert gs.make_move(((4, 3), (5, 2), None), is_check_game_over=False)
    assert gs.hands['b']['N'] == 1
    assert gs.hands['b']['P'] == 0


def test_setup_initial_board_leaves_nothing_a_never_played_object_would_not_have():
    played = GameState()
    _promote_a_pawn_on_the_back_rank(played)
    played.save_state()
    played.make_ai_move(((5, 2), (4, 2), None))   # leaves ai_history behind
    played.get_all_legal_moves()                  # populates the caches
    played.is_in_check('w')

    played.setup_initial_board()
    fresh = GameState()
    fresh.setup_initial_board()

    stale = []
    for field, expected in vars(fresh).items():
        if field in SETTINGS:
            continue
        actual = getattr(played, field)
        if actual != expected:
            stale.append(f"  {field}: after a new game {actual!r}, fresh {expected!r}")
    assert not stale, "setup_initial_board left state from the previous game:\n" + "\n".join(stale)
