#!/usr/bin/env bash
set -euo pipefail
parent=${PARENT_RUN:-logs/rsl_rl/sfyg_active_teacher_longitudinal_gpu1_5000_20261127_132341}
low=${LOW:-logs/rsl_rl/sfyg_robust_5000_gpu1_20261027_131013/model_5000.pt}
run=${RUN:?Set RUN to a new experiment directory}
checkpoint="$parent/train/model_5000.pt"
probe="$parent/probe/evaluation.json"
test -s "$checkpoint" && test -s "$probe" || { echo "Missing parent or probe under $parent" >&2; exit 1; }
mkdir "$run"
sha256sum "$low" "$checkpoint" > "$run/inputs.sha256"
entry=(python -u scripts/rsl_rl/train_sfyg_active_teacher.py --headless --device "${DEVICE:-cuda:1}"
       --kit_args=--/renderer/multiGpu/enabled=false --profile longitudinal --low_checkpoint "$low" --start_ab C)
"${entry[@]}" --mode train --teacher_checkpoint "$checkpoint" --probe_report "$probe" \
    --output_dir "$run/train_C" --num_envs "${NUM_ENVS:-512}" --seed 42 --max_iterations 200
test -s "$run/train_C/completion.json"
for stage in original 50 100 200; do
    model="$checkpoint"
    if [[ $stage != original ]]; then model="$run/train_C/model_${stage}.pt"; fi
    "${entry[@]}" --mode eval --teacher_checkpoint "$model" --output_dir "$run/$stage" \
        --num_envs 4 --episodes 3 --seed "${EVAL_SEED:-142}"
    test -s "$run/$stage/completion.json"
done
sha256sum -c "$run/inputs.sha256"
python scripts/rsl_rl/report_sfyg_active_c.py "$run" "$checkpoint" | tee "$run/comparison.tmp"
mv "$run/comparison.tmp" "$run/comparison.txt"
echo "[DONE] $run/comparison.txt"
