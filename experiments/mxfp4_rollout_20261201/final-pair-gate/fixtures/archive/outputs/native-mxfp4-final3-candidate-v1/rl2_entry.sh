#!/bin/bash
# Container entry for run_rl2step_rack65.sh: optional static MXFP4 dispatch table built
# from the live runtime identities, then the trainer under the same timeout as before.
set -euo pipefail
: "${RL2_RUN_ROOT:?}" "${RL2_CFG:?}"
python "$RL2_RUN_ROOT/rl2_module_import_receipts.py"
if [[ ${RL2_STATIC_DISPATCH:-0} == 1 ]]; then
  : "${LUMEN_MXFP4_STATIC_DISPATCH_TABLE:?}"
  [[ ! -e $LUMEN_MXFP4_STATIC_DISPATCH_TABLE ]] || { echo "NO-GO static table already exists" >&2; exit 3; }
  mkdir -p "$(dirname "$LUMEN_MXFP4_STATIC_DISPATCH_TABLE")"
  python "$RL2_RUN_ROOT/make_empty_table.py" --out "$LUMEN_MXFP4_STATIC_DISPATCH_TABLE"
  python - <<'PY'
import json
from lumen.ops.quantize import linear, mxfp4_static_dispatch as sd
state = sd.state()
print("RL2_STATIC_DISPATCH_STATE " + json.dumps(
    {"enabled": sd.ENABLED, "usable": state.get("usable"), "reason": state.get("reason"),
     "exact": state.get("exact_entries"), "bucketed": state.get("bucketed_entries"),
     "impl_hash": state.get("impl_hash"),
     "linear_has_static_branch": hasattr(linear, "_mxfp4_static_dispatch_gemm")}, sort_keys=True), flush=True)
if not (sd.ENABLED and state.get("usable") and hasattr(linear, "_mxfp4_static_dispatch_gemm")):
    raise SystemExit("NO-GO static MXFP4 dispatch is not usable in this container")
PY
fi
[[ ${RL2_TIMEOUT_S:-} =~ ^[1-9][0-9]*$ ]] || { echo "NO-GO RL2_TIMEOUT_S missing" >&2; exit 3; }
exec /usr/bin/timeout --signal=TERM --kill-after=60s "${RL2_TIMEOUT_S}s" \
  python -u -m lumenrl.trainer.main --config "$RL2_CFG"
