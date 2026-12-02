#!/usr/bin/env bash
# Paired longitudinal ACTIVE-arm warm starts. Run from repository root.
set -euo pipefail
parent=${PARENT_RUN:-logs/rsl_rl/sfyg_active_teacher_longitudinal_gpu1_5000_20261127_132341}
low=${LOW:-logs/rsl_rl/sfyg_robust_5000_gpu1_20261027_131013/model_5000.pt}
run=${RUN:?Set RUN to a new experiment directory}
updates=${ITERATIONS:-1000}
checkpoint="$parent/train/model_5000.pt"
probe="$parent/probe/evaluation.json"
test -s "$checkpoint" && test -s "$probe" || { echo "Missing active teacher or its probe under $parent" >&2; exit 1; }
mkdir "$run"
entry=(python -u scripts/rsl_rl/train_sfyg_active_teacher.py --headless --device "${DEVICE:-cuda:0}"
       --kit_args=--/renderer/multiGpu/enabled=false --profile longitudinal --low_checkpoint "$low")
evaluate() {
    "${entry[@]}" --mode eval --start_ab "$1" --teacher_checkpoint "$2" --output_dir "$3" \
        --num_envs 4 --episodes 3 --seed "${EVAL_SEED:-142}"
}
evaluate A "$checkpoint" "$run/original"
for group in A B; do
    "${entry[@]}" --mode train --start_ab "$group" --teacher_checkpoint "$checkpoint" --probe_report "$probe" \
        --output_dir "$run/train_$group" --num_envs "${NUM_ENVS:-512}" --seed 42 --max_iterations "$updates"
    evaluate "$group" "$run/train_$group/model_${updates}.pt" "$run/eval_$group"
done
python - "$run" <<'PY' | tee "$run/comparison.txt"
import json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
root = Path(sys.argv[1])
print("group Fx cases pass starts latency_s(median confirmed) restops zero_force_motion last2s_vx tail_vx_rms tail_cmd_rms arm_excursion_rad arm_peak_error_rad(mean)")
for label in ("original", "eval_A", "eval_B"):
    groups = defaultdict(list)
    report = json.loads((root/label/"evaluation.json").read_text())
    assert report["frozen_weights_verified"]
    for r in report["reports"]:
        groups[r["case"][0]].append(r)
    for fx, rows in sorted(groups.items()):
        times = [r["start_latency_s"] for r in rows if r["start_confirmed"]]
        def avg(key):
            values = [r[key] for r in rows if r[key] is not None]
            return round(mean(values),4) if values else "--"
        print(label, fx, len(rows), sum(r["passed"] for r in rows), len(times) if fx else "--",
              median(times) if times else "--", sum(r["stops_before_release"] for r in rows),
              sum(bool(r["zero_force_motion"]) for r in rows) if fx==0 else "--",
              avg("last2s_plateau_vx"), avg("tail_vx_rms"), avg("tail_cmd_vx_rms"),
              avg("max_arm_excursion_rad"), avg("max_arm_tracking_error_rad"))
PY
