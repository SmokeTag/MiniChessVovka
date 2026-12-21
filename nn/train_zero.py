"""Fit the network to its own self-play, over a replay buffer of recent iterations.

Separate from `nn.train` on purpose. That module fits the *alpha-beta teacher*: a hard
class label per position, and a headline metric -- held-out policy top-1 -- that only
means something because a stronger oracle produced the label. Here there is no oracle.
The policy target is a distribution (MCTS visit counts), the value target is the game's
own result, and "top-1 against the label" would just measure agreement with a search that
used this very network. Sharing one module would mean a flag on every line that differs;
the losses, the metrics and the data window are all different, so they are two modules.

The metrics that do mean something without an oracle:

    policy entropy   collapse detector. A zero run that stops exploring drives this to
                     ~0 and then trains on its own certainty forever.
    value MAE        against the game result, so ~1.0 at random init (predicting 0 for a
                     decisive game) falling as the value head learns who is winning.
    draw rate        tracked by the loop, not here, but it is the other collapse signal.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from nn import features, paths, selfplay, symmetry
from nn.model import MinihouseNet, masked_log_softmax, save_checkpoint, load_checkpoint

VALUE_WEIGHT = 1.0


def encode_records(records, progress_every=50_000, q_weight=0.0):
    """Self-play records -> (x, ragged policy indices, ragged policy probs, value, wdl, ragged legal).

    Like `nn.dataset.encode_records`, the record stores the position and not its encoding,
    so this is where the encoder is applied and a plane-layout change costs only a
    re-encode. Unlike it, the policy target is ragged in *two* arrays -- the visited
    action indices and their probabilities -- because a dense 2,196-wide target per
    position would be 8.8kB against a mean support of ~22.

    When `q_weight > 0` and records carry root `q`, the scalar and WDL value targets blend
    the terminal outcome `z` with the MCTS root value `q` (`(1 - w) * z + w * q`).
    """
    from nn import teacher

    n = len(records)
    x = np.empty((n,) + features.INPUT_SHAPE, dtype=np.float32)
    value = np.empty(n, dtype=np.float32)
    wdl = np.empty((n, 3), dtype=np.float32)
    pol_idx, pol_p, legal = [], [], []

    started = time.time()
    for i, rec in enumerate(records):
        gs = teacher.restore(rec)
        x[i] = features.encode(gs)
        z = float(rec["z"])
        if z > 0.5:
            z_wdl = (1.0, 0.0, 0.0)
        elif z < -0.5:
            z_wdl = (0.0, 0.0, 1.0)
        else:
            z_wdl = (0.0, 1.0, 0.0)

        if q_weight > 0.0 and "q" in rec:
            q = float(np.clip(rec["q"], -1.0, 1.0))
            value[i] = (1.0 - q_weight) * z + q_weight * q
            q_wdl = (max(q, 0.0), 1.0 - abs(q), max(-q, 0.0))
            wdl[i, 0] = (1.0 - q_weight) * z_wdl[0] + q_weight * q_wdl[0]
            wdl[i, 1] = (1.0 - q_weight) * z_wdl[1] + q_weight * q_wdl[1]
            wdl[i, 2] = (1.0 - q_weight) * z_wdl[2] + q_weight * q_wdl[2]
        else:
            value[i] = z
            wdl[i, 0], wdl[i, 1], wdl[i, 2] = z_wdl

        v = rec["visits"]
        pol_idx.append(np.asarray([a for a, _ in v], dtype=np.int32))
        pol_p.append(np.asarray([p for _, p in v], dtype=np.float32))
        legal.append(np.asarray(features.legal_indices(gs), dtype=np.int32))
        if progress_every and (i + 1) % progress_every == 0:
            print("  encoded %d/%d (%.0fs)" % (i + 1, n, time.time() - started), flush=True)
    return x, pol_idx, pol_p, value, wdl, legal


def _batches(n, batch, rng, shuffle=True):
    order = rng.permutation(n) if shuffle else np.arange(n)
    for s in range(0, n, batch):
        yield order[s:s + batch]


def _make_targets(sel, pol_idx, pol_p, legal, action_space, device):
    """Dense soft policy target and legal mask for one batch, scattered on the device.

    The dense form is 2.8MB a batch (256 x 2,196, float target plus bool mask) against
    ~90kB of ragged data, so it is built *on the GPU* from the small arrays rather than
    built on the host and copied over. Measured: 12.0ms a batch host-side, 1-2ms this
    way, against a 5ms training step -- host-side scatter was two thirds of training.

    The targets stay ragged in memory for the same reason: a stored dense target would
    be 8.8kB a position against a mean support of ~22 actions.
    """
    b = len(sel)
    target = torch.zeros((b, action_space), dtype=torch.float32, device=device)
    mask = torch.zeros((b, action_space), dtype=torch.bool, device=device)

    plens = np.fromiter((len(pol_idx[i]) for i in sel), dtype=np.int64, count=b)
    if plens.sum():
        rows = torch.from_numpy(np.repeat(np.arange(b, dtype=np.int64), plens)).to(device)
        cols = torch.from_numpy(np.concatenate([pol_idx[i] for i in sel]).astype(np.int64)).to(device)
        vals = torch.from_numpy(np.concatenate([pol_p[i] for i in sel]).astype(np.float32)).to(device)
        target[rows, cols] = vals

    llens = np.fromiter((len(legal[i]) for i in sel), dtype=np.int64, count=b)
    if llens.sum():
        lrows = torch.from_numpy(np.repeat(np.arange(b, dtype=np.int64), llens)).to(device)
        lcols = torch.from_numpy(np.concatenate([legal[i] for i in sel]).astype(np.int64)).to(device)
        mask[lrows, lcols] = True

    return target, mask


def soften(pol_p, temp):
    """Each policy target raised to 1/temp and renormalised; temp > 1 flattens it.

    Applied at training time, never stored: a record keeps the search's own visit
    distribution, so the same window can be trained at any temperature. temp == 1 returns
    the targets untouched (the same arrays, not copies).
    """
    if temp == 1.0:
        return pol_p
    out = []
    for p in pol_p:
        if p.size:
            q = np.power(p.astype(np.float64), 1.0 / temp)
            p = (q / q.sum()).astype(np.float32)
        out.append(p)
    return out


def run(records, out_path, epochs, batch, lr, weight_decay, value_weight,
        device, seed, channels, blocks, init_from=None, log=print, target_temp=1.0,
        augment=True, opt_state_path=None, arch="v1", q_weight=0.0, amp=False):
    import minichess_engine as rs
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    x, pol_idx, pol_p, value, wdl, legal = encode_records(records, q_weight=q_weight)
    # Every sharper-target experiment so far trained worse (1600 and 800 sims, and deep
    # targets on cheap games in z6q) and every softer one better, so the temperature is
    # a knob on the target itself, independent of the search that wrote it.
    pol_p = soften(pol_p, target_temp)
    n = len(records)
    # A record with no visits is value-only (playout cap randomization in nn/selfplay.py):
    # it gets a zero policy target, which contributes nothing to the cross-entropy, and
    # the policy loss is averaged over the records that do carry one so the value-only
    # share does not read as a smaller loss.
    has_pol = np.fromiter((len(p) > 0 for p in pol_idx), dtype=bool, count=n)
    n_pol = int(has_pol.sum())
    log("  training on %d positions%s%s"
        % (n, "" if n_pol == n else ", %d with a policy target" % n_pol,
           ", mirror-aug" if augment else ""))

    if init_from:
        net, _ = load_checkpoint(init_from, device=device)
    else:
        net = MinihouseNet(channels=channels, blocks=blocks, arch=arch).to(device)
    net.train()
    use_wdl = bool(getattr(net, "has_wdl", False))
    use_amp = bool(amp) and str(device).startswith("cuda") and torch.cuda.is_available()

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_state_path and os.path.exists(opt_state_path):
        try:
            opt.load_state_dict(torch.load(opt_state_path, map_location=device, weights_only=False))
            for pg in opt.param_groups:
                pg["lr"] = lr
                pg["weight_decay"] = weight_decay
            log("  restored optimizer state from %s" % opt_state_path)
        except Exception as exc:
            log("  ignoring incompatible optimizer state (%s); starting fresh" % exc)

    # A gather out of host memory costs 3.5ms a batch against a 5ms step, so the
    # inputs live on the device when they fit. 400k positions is 1.38GB of the 12GB
    # card and training never overlaps self-play, but the guard keeps a larger replay
    # window from turning into an OOM at 3am rather than a slower epoch.
    xt = torch.from_numpy(x)
    vt = torch.from_numpy(value)
    wt = torch.from_numpy(wdl)
    resident = False
    if device.startswith("cuda") and torch.cuda.is_available():
        need = x.nbytes + value.nbytes + wdl.nbytes
        free, _total = torch.cuda.mem_get_info()
        if need < 0.5 * free:
            xt = xt.to(device)
            vt = vt.to(device)
            wt = wt.to(device)
            resident = True
    log("  inputs %s (%.2f GB)%s"
        % ("on device" if resident else "on host", x.nbytes / 1e9,
           ", bf16" if use_amp else ""))

    # File-mirror permutation is an involution (`perm[perm] == arange`), so gathering
    # columns by `mirror_t` maps every legal action and policy mass to its exact mirror.
    mirror_t = torch.from_numpy(symmetry.ACTION_MIRROR).to(device) if augment else None

    history = []
    for epoch in range(1, epochs + 1):
        tot = {"p": 0.0, "np": 0, "v": 0.0, "ent": 0.0, "mae": 0.0, "n": 0}
        for sel in _batches(n, batch, rng):
            idx = torch.from_numpy(sel).to(xt.device)
            xb = xt[idx] if resident else xt[idx].to(device, non_blocking=True)
            vb = vt[idx] if resident else vt[idx].to(device, non_blocking=True)
            wb = wt[idx] if resident else wt[idx].to(device, non_blocking=True)
            target, mask = _make_targets(sel, pol_idx, pol_p, legal, rs.ACTION_SPACE, device)

            if augment:
                flip_mask = torch.from_numpy(rng.random(len(sel)) < 0.5).to(device)
                if flip_mask.any():
                    xb = xb.clone()
                    xb[flip_mask] = xb[flip_mask].flip(-1)
                    target[flip_mask] = target[flip_mask].index_select(1, mirror_t)
                    mask[flip_mask] = mask[flip_mask].index_select(1, mirror_t)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if use_wdl:
                        logits, pred, wdl_logits = net.forward_train(xb)
                    else:
                        logits, pred = net(xb)
                        wdl_logits = None
            else:
                if use_wdl:
                    logits, pred, wdl_logits = net.forward_train(xb)
                else:
                    logits, pred = net(xb)
                    wdl_logits = None

            logp = masked_log_softmax(logits.float(), mask)
            # Soft cross-entropy: the visit distribution is the label, so this is a
            # sum over the support rather than a lookup at one index. Averaged over
            # the rows that have a label; a value-only row's target is all zeros.
            kp = max(1, int(has_pol[sel].sum()))
            policy_loss = -(target * logp).sum() / kp
            pred = pred.float().reshape(-1)
            if use_wdl:
                log_wdl = F.log_softmax(wdl_logits.float(), dim=-1)
                value_loss = -(wb * log_wdl).sum(dim=-1).mean()
            else:
                value_loss = F.mse_loss(pred, vb)
            loss = policy_loss + value_weight * value_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                p = logp.exp()
                ent = -(p * logp.clamp_min(-30)).sum(-1).mean()
            k = len(sel)
            tot["p"] += policy_loss.item() * kp
            tot["np"] += kp
            tot["v"] += value_loss.item() * k
            tot["ent"] += ent.item() * k
            tot["mae"] += (pred - vb).abs().sum().item()
            tot["n"] += k

        m = tot["n"]
        row = {"epoch": epoch, "policy_loss": tot["p"] / max(1, tot["np"]),
               "value_loss": tot["v"] / m,
               "entropy": tot["ent"] / m, "value_mae": tot["mae"] / m}
        history.append(row)
        log("  epoch %2d  policy %.4f  value %.4f  entropy %.3f  value_mae %.3f"
            % (epoch, row["policy_loss"], row["value_loss"], row["entropy"], row["value_mae"]))

    if opt_state_path:
        os.makedirs(os.path.dirname(os.path.abspath(opt_state_path)), exist_ok=True)
        torch.save(opt.state_dict(), opt_state_path)

    save_checkpoint(out_path, net, meta={
        "trained_on": "selfplay",
        "positions": n,
        # Self-play values are game results, already in [-1, 1]: there is no centipawn
        # scale to record, and anything reading `value_scale` must treat 1.0 as "the
        # value head already speaks in outcomes".
        "value_scale": 1.0,
        "epochs": epochs,
        "target_temp": target_temp,
        "augment": augment,
        "q_weight": q_weight,
        "history": history,
    })
    return net, history


def main():
    ap = argparse.ArgumentParser(description="Fit the network to its own self-play.")
    ap.add_argument("--data", nargs="+", required=True, help="self-play run names (replay window)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--value-weight", type=float, default=VALUE_WEIGHT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--arch", choices=["v1", "v2"], default="v1")
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--opt-state", default=None,
                    help="path to persist AdamW state across iterations")
    ap.add_argument("--no-augment", action="store_true",
                    help="disable file-mirror symmetry augmentation")
    ap.add_argument("--q-weight", type=float, default=0.0,
                    help="blend MCTS root Q into value target: (1-w)*z + w*q")
    ap.add_argument("--amp", action="store_true",
                    help="use BF16 autocast on CUDA")
    ap.add_argument("--target-temp", type=float, default=1.0,
                    help="train on visits^(1/T), renormalised; > 1 softens the targets")
    args = ap.parse_args()

    records = []
    for name in args.data:
        records.extend(selfplay.load_records(name))
    print("replay window: %d records from %s" % (len(records), ", ".join(args.data)))
    run(records, args.out, args.epochs, args.batch, args.lr, args.weight_decay,
        args.value_weight, args.device, args.seed, args.channels, args.blocks, args.init_from,
        target_temp=args.target_temp, augment=not args.no_augment,
        opt_state_path=args.opt_state, arch=args.arch, q_weight=args.q_weight,
        amp=args.amp)


if __name__ == "__main__":
    main()
