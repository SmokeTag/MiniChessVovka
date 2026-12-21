#!/usr/bin/env python3
"""Generate a fixed, double-filtered balanced opening suite for `nn.arena --openings-file`.

Each opening is a 2..8 ply random legal walk deduplicated by final FEN and accepted only if:
  1. |alpha-beta depth-2| <= max_d2_cp   (fast pre-filter for hanging pieces / drop mates)
  2. |alpha-beta depth-4| <= max_d4_cp   (tactical balance check)
  3. |network MCTS value| <= max_net_q   (deep Crazyhouse positional/attack balance check)

Usage:
    ./venv/bin/python bench/gen_balanced_openings.py --count 500 --out bench/balanced_openings.json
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


def _quiet_ab(rs_gs, depth):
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


def _walk(rng, plies):
    gs = GameState()
    gs.setup_initial_board()
    moves = []
    for _ in range(plies):
        legal = gs.get_all_legal_moves()
        if not legal:
            return None, None
        mv = rng.choice(legal)
        if not gs.make_move(mv, False):
            return None, None
        if gs.needs_promotion_choice:
            piece = rng.choice(["R", "N", "B"])
            p = piece if gs.current_turn == "b" else piece.lower()
            gs.complete_promotion(p)
            mv = (mv[0], mv[1], p)
        moves.append(mv)
        gs.check_game_over()
        if gs.checkmate or gs.stalemate or gs.is_draw:
            return None, None
    if len(gs.get_all_legal_moves()) < 2:
        return None, None
    return gs, moves


def _serialize_move(mv):
    if mv[0] == "drop":
        return ["drop", mv[1], [mv[2][0], mv[2][1]]]
    return [[mv[0][0], mv[0][1]], [mv[1][0], mv[1][1]], mv[2]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--count", type=int, default=500, help="number of unique balanced openings")
    ap.add_argument("--plies", type=int, nargs=2, default=[2, 8])
    ap.add_argument("--max-d2", type=int, default=250)
    ap.add_argument("--max-d4", type=int, default=200)
    ap.add_argument("--max-net-q", type=float, default=0.25)
    ap.add_argument("--net-sims", type=int, default=800)
    ap.add_argument("--checkpoint", default="weights/v0.6-minihouse-zero-v2/best.pt")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--out", default="bench/balanced_openings.json")
    args = ap.parse_args()

    import torch
    from nn import mcts
    from nn.model import load_checkpoint

    rs.set_search_knobs({"use_book": False})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, _ = load_checkpoint(args.checkpoint, device=device)
    evaluator = mcts.Evaluator(net, device)

    rng = random.Random(args.seed)
    seen_fens = set()
    openings = []
    stats = {"walks": 0, "dup": 0, "rej_d2": 0, "rej_d4": 0, "rej_net": 0}
    started = time.time()

    while len(openings) < args.count:
        stats["walks"] += 1
        plies = rng.randint(args.plies[0], args.plies[1])
        gs, moves = _walk(rng, plies)
        if gs is None:
            continue
        rgs = ai._sync_to_rust(gs)
        fen = rs.to_fen(rgs)
        if fen in seen_fens:
            stats["dup"] += 1
            continue

        d2 = _quiet_ab(rgs, 2)
        if abs(d2) > args.max_d2:
            stats["rej_d2"] += 1
            continue

        d4 = _quiet_ab(rgs, 4)
        if abs(d4) > args.max_d4:
            stats["rej_d4"] += 1
            continue

        tree = mcts.search(rgs, evaluator, simulations=args.net_sims, batch=16)
        q_white = float(tree.value) if rgs.current_turn == "w" else -float(tree.value)
        if abs(q_white) > args.max_net_q:
            stats["rej_net"] += 1
            continue

        seen_fens.add(fen)
        openings.append({
            "fen": fen,
            "plies": len(moves),
            "moves": [_serialize_move(m) for m in moves],
            "d4_cp": round(d4, 1),
            "net_q": round(q_white, 3),
        })
        if len(openings) % 50 == 0:
            print(f"  {len(openings):3d}/{args.count} accepted  "
                  f"({time.time() - started:.1f}s, walks={stats['walks']}, "
                  f"rej d2={stats['rej_d2']} d4={stats['rej_d4']} net={stats['rej_net']})",
                  flush=True)

    payload = {
        "meta": {
            "count": len(openings),
            "plies": list(args.plies),
            "max_d2_cp": args.max_d2,
            "max_d4_cp": args.max_d4,
            "max_net_q": args.max_net_q,
            "net_sims": args.net_sims,
            "checkpoint": args.checkpoint,
            "seed": args.seed,
            "stats": stats,
        },
        "openings": openings,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")
    print(f"wrote {len(openings)} balanced openings to {args.out} in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
