#!/usr/bin/env bash
# Assert a run's first checkpoint is the network size it was asked for.
# Exists because nn.zero silently trained a 64x6 for every from-scratch run before e5adfb5.
set -euo pipefail
cd "$(dirname "$0")"
RUN="${1:?usage: check_run_shape.sh <run> <channels> <blocks>}"; CH="${2:?}"; BL="${3:?}"
CKPT="$HOME/.local/share/minihouse-zero/zero/$RUN/checkpoints/iter000.pt"
until [ -s "$CKPT" ]; do sleep 60; done
./venv/bin/python - "$CKPT" "$CH" "$BL" <<'PY'
import re, sys, torch
p, ch, bl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ck = torch.load(p, map_location="cpu", weights_only=False)
sd = ck["state_dict"]
got_ch = sd["stem.0.weight"].shape[0]
got_bl = len({int(m.group(1)) for k in sd for m in [re.match(r"trunk\.(\d+)\.", k)] if m})
ok = (got_ch, got_bl) == (ch, bl)
print("%s %s: asked %dx%d, wrote %dx%d, %d params"
      % ("OK" if ok else "WRONG SIZE --", p, ch, bl, got_ch, got_bl,
         sum(v.numel() for v in sd.values())))
sys.exit(0 if ok else 1)
PY
