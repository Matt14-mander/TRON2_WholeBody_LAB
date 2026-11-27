#!/usr/bin/env bash
set -euo pipefail
: "${LOW:?Path to the original robust model_5000.pt}"
: "${RUN:?Set a fresh absolute output directory}"
: "${ASSETS:?Path to the populated robot_description directory}"
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
base=e7cb47167766218272652dac35cd824c615164f2
low=$(realpath "$LOW")
assets=$(realpath "$ASSETS")
test -f "$assets/tron2/SFYG_TRON2A/usd/robot.usd"
printf '%s  %s\n' 09874b232d6f0b5834724129b24b4a307b84d9395aa408b6440b702ac9266114 "$low" | sha256sum -c -
git -C "$repo" cat-file -e "$base^{commit}"
mkdir "$RUN"
run=$(cd "$RUN" && pwd)
# v4 has a different PPO implementation. Use the original robust sources in
# a private checkout, without switching the running teacher's working tree.
git clone --quiet --local --no-checkout "$repo" "$run/source"
cd "$run/source"
git checkout --quiet --detach "$base"
git apply "$here/runner.patch"
cp "$here/yaw_commands.py" "$here/paired_lr.py" scripts/rsl_rl/
rmdir robot_description
ln -s "$assets" robot_description
export LIVESTREAM=0
common=(--phase robust --headless --device "${DEVICE:-cuda:0}" --kit_args=--/renderer/multiGpu/enabled=false)
entry=scripts/rsl_rl/train_sfyg_reset.py
iters=${ITERATIONS:-1000}
# Recover the physical training distribution from the parent checkpoint.
python - "$low" > "$run/physics.args" <<'PY'
import sys, torch
c = torch.load(sys.argv[1],map_location='cpu',weights_only=False)['sfyg_reset_contract']
r = c['robustness']
for k, vals in [('payload_mass',[r['nominal_mass_kg']]), ('payload_mass_range',r['mass_range']),
                ('friction_scale_range',r['friction_scale_range']), ('force_n',[r['max_force_n']]),
                ('nominal_fraction',[r['nominal_fraction']])]:
    print('--'+k, *map(float,vals), sep='\n')
PY
mapfile -t physics < "$run/physics.args"
for group in A B; do
    python -u "$entry" "${common[@]}" "${physics[@]}" --mode train --yaw_case "$group" \
        --checkpoint_path "$low" --num_envs "${NUM_ENVS:-1024}" --max_iterations "$iters" \
        --seed "${SEED:-42}" --save_interval "${SAVE_INTERVAL:-250}" --output_dir "$run/$group"
    test -s "$run/$group/model_$iters.pt"
    test -s "$run/$group/optimizer_rates.json"
done
cmp "$run/A/optimizer_rates.json" "$run/B/optimizer_rates.json"
for group in original A B; do
    ckpt="$low"
    if [[ "$group" != original ]]; then ckpt="$run/$group/model_$iters.pt"; fi
    for case in direct_neg direct_pos handoff side_pos; do
        python -u "$entry" "${common[@]}" --mode eval --yaw_case "$case" --checkpoint_path "$ckpt" \
            --payload_mass .5 --payload_mass_range .5 .5 --friction_scale_range 1 1 --force_n 0 \
            --nominal_fraction 1 --command 0 0 0 --num_envs 1 --episodes "${EPISODES:-5}" --seed "${EVAL_SEED:-142}" \
            --output_dir "$run/eval/$group/$case"
        test -s "$run/eval/$group/$case/evaluation.json"
    done
done
python "$here/report.py" "$run" --episodes "${EPISODES:-5}" | tee "$run/comparison.txt"
