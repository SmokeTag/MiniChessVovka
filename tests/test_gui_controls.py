#!/usr/bin/env python3
"""Control layout invariants for the Pygame front end.

`docs/GUI.md` states that hit regions are produced by the code that draws each control,
"so a control can never be clickable where it is not visible". That holds for a single
control and its own rect; it says nothing about two controls claiming the *same* rect,
which is a different failure and a silent one.

It happened: the Engine toggle and Save-position-to-book were both drawn at
`button_grid(6, 0, span=2)`. Drawing is sequential, so the later one painted over the
earlier and the Engine button was never visible; hit-testing iterates `hits['buttons']`
in insertion order and returns on the first match, and the Engine button is inserted
first — so clicking the control that read "Save position to book" toggled the engine.
One control invisible but live, the other visible but unreachable, and every unit test
that merely asked "is the button registered?" passed.

This is the machine-checkable form of the invariant. It renders a real frame and asserts
that no two hit regions overlap, under a couple of window sizes and UI states so a
collision cannot hide behind one particular geometry.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Must be set before pygame opens a display; there is no screen on CI or in a headless
# checkout, and this test does not need one.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

pygame = pytest.importorskip("pygame")

@pytest.fixture(scope="module")
def game():
    pygame.init()
    if not pygame.display.get_init():
        pytest.skip("no usable SDL video driver")
    import main
    return main

def _groups(frame_hits):
    """Named rects per hit group.

    Grouped, not flattened: `hits['wheel']` deliberately re-registers the stepper rects
    so the mouse wheel nudges whichever stepper it is over (docs/GUI.md), and that is a
    different input channel rather than a collision. Two entries in the *same* group are
    two things competing for the same click.
    """
    out = {}
    for group, entries in frame_hits.items():
        if not isinstance(entries, dict):
            continue
        out[group] = [(name, rect) for name, rect in entries.items()
                      if isinstance(rect, pygame.Rect)]
    return out

@pytest.mark.parametrize("size", [(1280, 1000), (1100, 1562)])
@pytest.mark.parametrize("show_hint", [True, False])
def test_no_two_controls_share_a_region(game, size, show_hint):
    g = game.Game()
    g.resize(*size)
    g.ui.show_hint = show_hint
    g.relayout()
    g.ui.can_save_book = True   # so the book button is drawn and registered
    g.ui.can_undo = True
    g.render()

    groups = _groups(g.hits)
    assert groups.get('buttons'), "the frame registered no buttons at all"

    for group, regions in groups.items():
        for i, (name_a, rect_a) in enumerate(regions):
            for name_b, rect_b in regions[i + 1:]:
                overlap = rect_a.clip(rect_b)
                assert overlap.width == 0 or overlap.height == 0, (
                    "%s/%s and %s/%s overlap at %s — the one inserted first takes the "
                    "clicks, the one drawn last takes the pixels"
                    % (group, name_a, group, name_b, overlap))

@pytest.mark.parametrize("size", [(760, 500), (1000, 640), (1100, 740), (1280, 800),
                                  (1280, 1000), (2560, 1440)])
@pytest.mark.parametrize("rows", [0, 1, 2, 3, 4])
def test_panel_bands_never_paint_over_each_other(game, size, rows):
    """The panel is a stack of bands, and the stack has to fit.

    `docs/GUI.md` reserves fixed heights for the header, the controls and the toast and
    lets only the move list flex. Adding a control row is therefore not free: at a short
    window with four hint lines the bands wanted more panel than existed, and the move
    list's minimum height turned "no room" into the move list and the analysis band
    painting over the toast. Nothing failed and nothing said so — it just looked wrong.

    Every band is checked against every other rather than only the pair that broke,
    because the next row added will run out of room somewhere else.
    """
    from layout import Layout

    frame = Layout(*size, analysis_rows=rows)
    bands = [(name, getattr(frame, name))
             for name in ('header', 'controls', 'analysis', 'movelist', 'toast')]
    for i, (name_a, rect_a) in enumerate(bands):
        for name_b, rect_b in bands[i + 1:]:
            overlap = rect_a.clip(rect_b)
            assert overlap.width == 0 or overlap.height == 0, (
                "%s and %s overlap at %s in a %dx%d window with %d hint lines"
                % (name_a, name_b, overlap, size[0], size[1], rows))

    assert frame.analysis_rows <= rows, "the band grew rows nobody asked for"
    assert frame.controls.bottom <= frame.win_h, "the controls ran off the window"

def test_the_engine_toggle_is_present_and_its_own_control(game):
    g = game.Game()
    g.resize(1280, 1000)
    g.ui.can_save_book = True
    g.render()

    buttons = g.hits['buttons']
    assert 'toggle_engine' in buttons, "the engine selector is not clickable"
    assert 'toggle_hint_engine' in buttons, "the hint engine selector is not clickable"
    assert 'save_book' in buttons
    assert buttons['toggle_engine'] != buttons['save_book'], (
        "the engine toggle and the book button are the same rect again")
    assert buttons['toggle_engine'] != buttons['toggle_hint_engine'], (
        "the engine toggle and hint engine toggle share a rect")


def test_hint_key_tracks_hint_engine_and_budget(game):
    g = game.Game()
    g.refresh_position_key()

    g.ui.hint_engine = 'alphabeta'
    ab_key = g.hint_key()
    assert ab_key[1] == 'alphabeta'

    g.ui.hint_engine = 'network'
    net_key = g.hint_key()
    assert net_key[1] == 'network'
    assert net_key != ab_key

    g.ui.net_seconds = 2.0
    assert g.hint_key() != net_key


def _differing_pixels(a, b):
    """Coordinates where two same-size surfaces differ.

    Row-slice comparison first so this stays a byte compare in C for the ~99% of rows
    that match; `pygame.surfarray` would be the obvious tool but it needs numpy, which
    the test suite deliberately runs without.
    """
    w, h = a.get_size()
    to_bytes = getattr(pygame.image, 'tobytes', pygame.image.tostring)
    ra, rb = to_bytes(a, 'RGB'), to_bytes(b, 'RGB')
    stride = w * 3
    out = []
    for y in range(h):
        lo = y * stride
        if ra[lo:lo + stride] == rb[lo:lo + stride]:
            continue
        for x in range(w):
            px = lo + x * 3
            if ra[px:px + 3] != rb[px:px + 3]:
                out.append((x, y))
    return out


def test_a_promoted_piece_is_marked_and_only_on_its_own_square(game):
    """A promoted piece returns to the hand as a pawn, so it must not look like the
    piece it became. The marker is the only thing that says so on the board."""
    g = game.Game()
    g.resize(1280, 1000)
    g.relayout()

    g.gs.board = [
        ['.', '.', '.', '.', '.', 'k'],
        ['.', 'P', '.', '.', '.', 'p'],
        ['.', '.', '.', 'n', '.', '.'],
        ['.', '.', '.', '.', '.', '.'],
        ['P', '.', '.', '.', '.', '.'],
        ['K', 'R', '.', 'B', '.', '.'],
    ]
    g.gs.find_kings()
    g.gs.current_turn = 'w'
    assert g.gs.make_move(((1, 1), (0, 1), 'N'), is_check_game_over=False)
    assert g.gs.promoted_pieces == {(0, 1)}

    g.render()
    marked = g.screen.copy()

    g.gs.promoted_pieces = set()          # same position, same knight, no marker
    g.render()

    changed = _differing_pixels(marked, g.screen)
    assert changed, "a promoted piece rendered identically to a real one"

    square = g.layout.square_rect(0, 1, g.ui.flipped)
    outside = [c for c in changed if not square.collidepoint(c)]
    assert not outside, (
        "the marker painted %d pixels outside the square it belongs to, first at %s"
        % (len(outside), outside[0]))

    # A dot, not a wash over the piece: it must stay in the corner and stay small.
    assert len(changed) < square.width * square.height * 0.1, (
        "the marker covers %d pixels of a %dx%d square — too much of the piece"
        % (len(changed), square.width, square.height))
