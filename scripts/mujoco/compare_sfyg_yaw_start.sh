#!/usr/bin/env bash
set -euo pipefail
entry="$(dirname "$0")/run_sfyg.py"
: "${BUNDLE:?Set BUNDLE to the exported robust_5000 directory}"
: "${OUT:?Set OUT to a new results directory}"
mkdir "$OUT"
for seed in 142 143 144 145 146; do
  for mode in off on; do
    flags=()
    if [[ "$mode" == on ]]; then flags+=(--yaw-start-assist); fi
    python -u "$entry" --bundle_dir "$BUNDLE" --profile yaw-step --command 0 0 -0.30 \
      --duration 20 --headless --seed "$seed" "${flags[@]}" --output_dir "$OUT/${seed}_$mode"
  done
done
python - "$OUT" <<'PY' | tee "$OUT/comparison.txt"
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
print("seed mode complete latency_s handoff_sim_s boost_s turn_deg release_drift_deg tail_stable")
for seed in range(142, 147):
    for mode in ("off", "on"):
        report = json.loads((root / f"{seed}_{mode}" / "evaluation.json").read_text())
        metrics = report["yaw_test"]
        keys = ("start_latency_s", "handoff_sim_s", "boost_s", "turn_deg", "release_drift_deg")
        values = ["--" if metrics.get(k) is None else f"{metrics[k]:.2f}" for k in keys]
        print(seed, mode, report["completed"], *values, metrics["release_stable"])
PY
