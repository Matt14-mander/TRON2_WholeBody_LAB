#!/usr/bin/env bash
# Strict chain: Isaac adaptation -> fresh PPO; each stage leaves a report.
set -euo pipefail
: "${LOW:?Set LOW to the original robust_5000 checkpoint or verified export directory}"
: "${RUN:?Set RUN to a new experiment directory}"
DEVICE=${DEVICE:-cuda:0}
NUM_ENVS=${NUM_ENVS:-512}
ITERATIONS=${ITERATIONS:-5000}
AMP=${AMP:-0.15}
PROFILE=${PROFILE:-omni}
mkdir -p "$RUN"
COMMON=(--profile "$PROFILE" --low_checkpoint "$LOW" --amplitude "$AMP" --seed 42 --headless --device "$DEVICE" --kit_args=--/renderer/multiGpu/enabled=false)
python -u scripts/rsl_rl/train_sfyg_active_teacher.py --mode probe "${COMMON[@]}" --num_envs 4 --episodes 3 --output_dir "$RUN/probe"
python - "$RUN/probe" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
assert json.loads((p/'completion.json').read_text())['completed']
assert json.loads((p/'evaluation.json').read_text())['passed'], 'Adaptation failed; do not start training'
PY
python -u scripts/rsl_rl/train_sfyg_active_teacher.py --mode smoke "${COMMON[@]}" --num_envs 4 --max_iterations 2 --output_dir "$RUN/smoke"
python - "$RUN/smoke" <<'PY'
import json,sys
from pathlib import Path
assert json.loads((Path(sys.argv[1])/'completion.json').read_text())['completed']
PY
python -u scripts/rsl_rl/train_sfyg_active_teacher.py --mode train "${COMMON[@]}" --probe_report "$RUN/probe/evaluation.json" --num_envs "$NUM_ENVS" --max_iterations "$ITERATIONS" --save_interval 250 --output_dir "$RUN/train"
python - "$RUN/train" <<'PY'
import json,sys
from pathlib import Path
assert json.loads((Path(sys.argv[1])/'completion.json').read_text())['completed']
PY
if [[ "$PROFILE" == longitudinal ]]; then
    python -u scripts/rsl_rl/train_sfyg_active_teacher.py --mode eval "${COMMON[@]}" --num_envs 4 --episodes 3 --teacher_checkpoint "$RUN/train/model_${ITERATIONS}.pt" --output_dir "$RUN/eval"
    python - "$RUN/eval/evaluation.json" <<'PY'
import json, sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text())
assert report['passed'] and report['frozen_weights_verified'], 'Teacher evaluation failed; inspect eval/evaluation.json'
PY
fi
