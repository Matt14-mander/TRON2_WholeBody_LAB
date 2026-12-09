#!/usr/bin/env bash
# Independent tmux jobs sharing the immutable 8000-update teacher.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
log="$root/logs/rsl_rl"
source_run="$log/sfyg_omni_scratch_2048_7aZg8ht6"
base="$source_run/closedloop_8000_oftxUsTD/eval"
teacher="$source_run/train/model_8000.pt"
probe="$log/sfyg_handle_8N_calibrated_7ahEJNFw/probe.json"
low="$log/sfyg_robust_5000_gpu1_20261027_131013/model_5000.pt"
job=${1:-}
target=${2:-12000}
files=("$teacher" "$low")
case "$job" in
    teacher)
        [[ "$target" =~ ^[1-9][0-9]*$ ]] && (( target > 8000 )) || exit 2
        session="sfyg_teacher_$target"
        files+=("$probe")
        gpu=${GPU:-1}
        ;;
    student)
        session=sfyg_student_from_8000
        files+=("$base/run.json" "$base/evaluation.json" "$base/steps.jsonl")
        gpu=${GPU:-0}
        ;;
    *) echo "Usage: bash $0 teacher [total_updates] | student" >&2; exit 2 ;;
esac
for f in "${files[@]}"; do
    test -s "$f" || { echo "Missing $f" >&2; exit 1; }
done

if [[ ${3:-} != --worker ]]; then
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo "Already running: tmux attach -t $session"
        exit 0
    fi
    : "${CONDA_PREFIX:?Activate limx first}"
    conda_bin=${CONDA_EXE:-$(type -P conda)}
    test -x "$conda_bin"
    out=$(mktemp -d "$log/${session}_XXXXXXXX")
    printf -v command '%q ' "$conda_bin" run --no-capture-output -p "$CONDA_PREFIX" bash \
        "$root/scripts/rsl_rl/start_sfyg_from_8000.sh" "$job" "$target" --worker "$out" "$gpu"
    tmux new-session -d -s "$session" -c "$root" "$command 2>&1 | tee '$out/console.log'"
    echo "$out" | tee "$log/latest_${session}.txt"
    echo "tmux attach -t $session"
    exit 0
fi

out=$4
export CUDA_VISIBLE_DEVICES=$5
export OMP_NUM_THREADS=2
entry=scripts/rsl_rl/train_sfyg_active_teacher.py
common=(--handle_omni --profile omni --low_checkpoint "$low" --headless --device cuda:0
        --kit_args=--/renderer/multiGpu/enabled=false)
if [[ "$job" == teacher ]]; then
    python -u "$entry" "${common[@]}" --mode train --resume_omni \
        --teacher_checkpoint "$teacher" --probe_report "$probe" --seed 42 \
        --num_envs 2048 --max_iterations "$target" --save_interval 500 --output_dir "$out/train"
    test -s "$out/train/model_${target}.pt"
    test -s "$out/train/completion.json"
    echo "[DONE] $out/train/model_${target}.pt"
else
    eval_args=(--mode eval --seed 142 --episodes 3 --num_envs 4)
    python -u "$entry" "${common[@]}" "${eval_args[@]}" --teacher_checkpoint "$teacher" \
        --handle_diagnostic turn_sequences --output_dir "$out/turns"
    python -u scripts/rsl_rl/distill_sfyg_handle_student.py --teacher "$teacher" \
        --base "$base" --turns "$out/turns" --out "$out/train"
    python -u "$entry" "${common[@]}" "${eval_args[@]}" --student_jit "$out/train/student_jit.pt" \
        --output_dir "$out/eval"
    python scripts/rsl_rl/report_sfyg_handle_eval.py "$out/eval" | tee "$out/comparison.txt"
    echo "[DONE] $out/comparison.txt"
fi
