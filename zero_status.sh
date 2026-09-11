#!/usr/bin/env bash
# Where a zero run got to: its status, one line per iteration, the tail of its log.
#   ./zero_status.sh            the running run
#   ./zero_status.sh zero5      a named one
RUN="${1:-$(pgrep -af 'nn\.zero .*--run ' | sed -n 's/.*--run \([^ ]*\).*/\1/p' | sort -u | head -1)}"
[ -n "$RUN" ] || { echo "nothing is running -- name a run (./run_zero.sh lists them)" >&2; exit 2; }
cd "$(dirname "$0")"
D="${MINIZERO_DATA:-$HOME/.local/share/minihouse-zero}/zero/$RUN"
[ -d "$D" ] || { echo "no run directory at $D" >&2; exit 1; }
echo "== $RUN =="
[ -f "$D/status.json" ] && cat "$D/status.json"
echo "-- per-iteration --"
[ -f "$D/log.jsonl" ] && ./venv/bin/python - "$D/log.jsonl" <<'PY'
import json,sys
for line in open(sys.argv[1]):
    r=json.loads(line); t=r.get("train") or {}; e=r.get("eval") or {}; sp=r.get("selfplay") or {}
    print("iter %2d  %5.1f min  games %-5s  policy %.3f  value %.3f  entropy %.3f  mae %.3f  %s"
          % (r["iteration"], r["seconds"]/60, sp.get("games"), t.get("policy_loss",0),
             t.get("value_loss",0), t.get("entropy",0), t.get("value_mae",0),
             ("vs d%d: %.3f" % (e["depth"], e["score"])) if e else ""))
PY
echo "-- tail --"; tail -5 "$D/run.log" 2>/dev/null
