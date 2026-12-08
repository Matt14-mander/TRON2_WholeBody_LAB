#!/usr/bin/env bash
# Run from the repository root inside the activated limx environment.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
cd "$root"
log="$root/logs/rsl_rl"
low="$log/sfyg_robust_5000_gpu1_20261027_131013/model_5000.pt"
previous="$log/sfyg_handle_8N_calibrated_7ahEJNFw"
data="$previous/closedloop_3000_OZ6Y7pva/eval"
for f in "$low" "$previous/probe.json" "$data/run.json" "$data/evaluation.json" "$data/steps.jsonl"; do
    test -s "$f" || { echo "Missing $f" >&2; exit 1; }
done

if [[ ${1:-} == --worker ]]; then
    out=$2
    export CUDA_VISIBLE_DEVICES=${3:-1}
    export OMP_NUM_THREADS=2
    python -u scripts/rsl_rl/train_sfyg_active_teacher.py \
        --mode train --handle_omni --profile omni --scratch_prewarm "$data" \
        --low_checkpoint "$low" --probe_report "$previous/probe.json" \
        --num_envs 2048 --max_iterations 8000 --save_interval 500 --seed 42 \
        --device cuda:0 --headless --kit_args=--/renderer/multiGpu/enabled=false \
        --output_dir "$out/train" 2>&1 | tee "$out/train.log"
    test -s "$out/train/model_8000.pt"
    test -s "$out/train/completion.json"
    echo "Training complete: $out/train/model_8000.pt" | tee -a "$out/train.log"
    exit 0
fi

session=sfyg_omni_scratch_2048
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "Session already running: tmux attach -t $session"
    exit 0
fi
: "${CONDA_PREFIX:?Activate limx first}"
conda_bin=${CONDA_EXE:-$(type -P conda)}
test -x "$conda_bin"
out=$(mktemp -d "$log/sfyg_omni_scratch_2048_XXXXXXXX")
# Pass the exact activated conda prefix even when the tmux server predates this shell.
printf -v command '%q ' "$conda_bin" run --no-capture-output -p "$CONDA_PREFIX" bash "$root/scripts/rsl_rl/start_sfyg_scratch_2048.sh" --worker "$out" "${GPU:-1}"
tmux new-session -d -s "$session" -c "$root" "$command"
printf '%s\n' "$out" | tee "$log/latest_sfyg_omni_scratch_2048.txt"
echo "tmux attach -t $session"
