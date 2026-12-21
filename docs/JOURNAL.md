# Journal

A running, timestamped log of what the zero loop is doing and why, newest entry last. The
measurements behind each line are in `docs/TUNING.md`; the run definitions are in
`zero_runs.conf`. Runs are counted within a programme so it is clear how far it has got.

## Programme 2 -- from the 400-sim result onward (2026-09-16)

Authorised as six runs, then extended to "many rounds"; the counter keeps going.

| when | run | what | result |
| --- | --- | --- | --- |
| 09-16 23:41 -> 09-17 02:41 | **1** z6n | 200 self-play sims from z6g:99 to iter125, control z6k (400) | level or a little better: +8 +/- 11 head to head, +15 +/- 5 pooled on the bar, at 70% of the cost. 200 becomes the setting |
| 09-17 02:42 -> 02:57 | check | z6n vs z6k at 800 sims a side | +1 +/- 11: nothing is tuned to a budget |
| 09-17 02:57 -> 08:23 | **2** z6n | main line continued to iter165 at 200 sims, confirmed vs zero3/iter046 on fresh openings | **iter135 +83 +/- 11, iter165 +70 +/- 11: the record by a distance.** Flat from iter126 |
| 09-17 08:25 -> 11:32 | **3** z6o | lr 3e-5 from z6n:140 to iter165, control z6n | no: +12 +/- 11 head to head, +9 +/- 5 pooled on the bar, level elsewhere, still flat. The rate is not the lever any more |
| 09-17 09:00 | | committed `cb24c54`; archived z6n/iter135 as `weights/v0.5-fewer-sims-beats-record`; opened worktree `../chess-pcr` on branch `playout-cap-randomization` | |
| 09-17 09:00 -> 09:07 | code | playout cap randomization built on branch `playout-cap-randomization` (`--full-sims`, `--full-frac`; value-only records; tests pass, 53/53). Merges into main between runs, since a running self-play re-imports `nn/` from disk | |

| 09-17 11:35 | | merged `playout-cap-randomization` into main; worktree removed | |
| 09-17 11:36 -> | **4** z6q | playout cap: 200 sims, targets from 800 on 1/4 of moves, from z6g:99 to iter125, control z6n | reached iter115, then the machine was rebooted; idle until 09-18 |
| 09-18 19:52 -> 22:10 | **4** z6q | resumed from iter116 | **worse: -15 +/- 11 head to head, -15 +/- 5 pooled on the bar.** Deeper targets on the same cheap games train worse; depth hurts the targets, not the games |
| 09-19 00:46 -> 00:47 | **5** z6p | 100 sims from z6g:99, control z6n | first iteration wrote 5000 empty games: the playout-cap merge sent plain self-play to a 0-sim search. Stopped before any training |
| 09-19 00:47 -> 00:50 | fix | `9eb8451`: plain self-play searches at `--sims` again; the test that missed it now fails on the old code. Only z6p was affected; z6q ran capped | |
| 09-19 00:50 -> 03:59 | **5** z6p | relaunched, empty iteration removed | **worse: -34 +/- 11 head to head**, -9 +/- 5 pooled on the bar, and only 8% cheaper. The sims curve turns at 200 |
| 09-19 04:00 | | merged `target-temperature` into main | |
| 09-19 04:00 -> 07:40 | **6** z6r | policy targets at T=2 on 200-sim self-play, from z6g:99 to iter125, control z6n | **much worse: -125 +/- 15 head to head**, -68 on the bar and still falling; self-play entropy ran away 0.88 -> 1.92. Softness is not the lever |
| 09-19 04:06 | | queued **7** z5b to start by itself when z6r's evaluation ends (`night/night4.sh`, judged at equal time against v0.5 = z6n/iter135 at 600 sims) | |
| 09-19 07:40 -> 10:56 | **7** z5b | started on its own after z6r; 128x10 from z5a:29 at the new recipe, to iter069 | **stopped by the user after iter046** (17 of 40 iterations, 12.3 min each). Not evaluated yet |
| 09-19 07:55 | measure | self-play's batch of 128 flattens a 200-sim target (entropy 1.71 vs 1.15 at batch 16) with little change to its top move: every sims result is partly a batch result. Registered z6s | |
| 09-19 07:55 | | queued **8** z6s to start by itself when z5b's evaluation ends | |
| 09-19 10:51 | | the user asked to stop after the current iteration: z5b flagged, its evaluation and the queued z6s cancelled. Nothing is running | |
| 12-20 21:18 | check | evaluated paused z5b/iter046 (200g, --seed 7): +58 Elo vs own start z5a/iter029 (0.583 +/- 0.035), but -87 Elo vs v0.5 at exact 1.0x equal time (0.378 +/- 0.034, 400 vs 600 sims, 18ms each) | new recipe lifted 128x10, still well behind 64x6 at equal time |
| 12-20 21:20 -> 21:33 | code | V2 stack implemented: MCTS V2 (FPU reduction 0.25 + MCTS-Solver + Zobrist eval cache + frozen JIT), mirror symmetry + persistent optimizer + Q-blending in `train_zero.py`, cross-game batched self-play, Model V2 (sparse SE + 2-conv policy + WDL, checkpoint format 2), and Chess.com bot `--engine network` | MCTS V2 beats V1 by +30 Elo at 0.93x clock (+37 equal-time) before 1.35x JIT speedup; cross-game batching +32% faster and drops target entropy 1.04 -> 0.78. Registered `v2_64` and `v2_96` |
| 12-21 00:34 -> 04:36 | **V2-1** v2_64 | 64x6 V2 from scratch to iter040 (4.0h, 1,319 plies/s, 21% draws, value_mae 0.248) | **beat v0.5 from scratch in 41 iters**: iter040 vs v0.5(480) = 0.522 (+16 Elo, 0.99x clock); vs d4 0.757 (+198); vs d6 0.670 (+123 at 0.06x) |
| 12-21 04:56 -> 06:47 | **V2-2** v2_64b | LR drop 5e-4 -> 1.25e-4 from v2_64:40 (carrying optimizer moments), iter041–058 (1.84h, value_mae 0.234) | **new champion**: vs v0.5(480) = 0.540 (+28, seed 7) and 0.520 (+14, 600g seed 11, exact 1.00x clock; pooled 800g = 0.525, +17 Elo). vs v0.5 legacy MCTS V1 = **0.580 (+56)**. vs d4 0.760 (+200), vs d6 0.665 (+119 at 0.06x), **vs d8 (16k sims) = 0.700 (+147, +14 =0 -6) at 0.09x clock (366ms vs 4,096ms)** |
| 12-21 06:47 -> 08:43 | **V2-3** v2_96w | 96x8 V2 warm-started on v2_64b's 1.9M-pos window (6 ep), then 10 self-play iters (iter007–016, 1.56h, BF16, lr 2.5e-4) | climbed +28 Elo in self-play (iter000 -38 -> iter016 -10 Elo vs v2_64b(480) at 1.01x clock; -5 vs v0.5(580) at 0.97x). Much closer than old 128x10 (-54 to -96), though 64x6 V2 still leads at equal time |
| 12-21 09:40 | archive | archived `v2_64b/iter058` as `weights/v0.6-minihouse-zero-v2` (tag `v0.6-minihouse-zero-v2`) | new milestone record |

Planned next (after `v0.6-minihouse-zero-v2`):
- Continue `v2_64b` (e.g. iter059–100) or test higher game volume (`GAMES=10000`) / `c_puct` on top of the V2 stack.
- Continue `v2_96w` with an LR drop to `1.25e-4` to see if `96x8` overtakes `64x6` with another 15–20 iterations.
- Investigate the persistent ~18% `d2` loss rate on `--seed 11` (inspect the 36 lost games against depth-2 to see if they are opening-walk tactical traps or a specific drop-mate blind spot).
