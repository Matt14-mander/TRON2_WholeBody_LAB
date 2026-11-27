# Bounded active-arm PAINT baseline

This is an independent experimental pipeline. Original SFYG locomotion, PPO,
T0/T1 teacher and S1 student sources are unchanged. It is not a hardware runner.

Development branch: `paint-teacher-guide`; hardware deployment remains on `sim2real`.
This branch imports the required SFYG reset/T1/MuJoCo dependencies unchanged from
`sim2real` at `e6dddfb`. Its older locomotion/PPO files are aligned to the already
validated `f441d67` source baseline; this is dependency alignment, not new policy tuning.

## Contract

- Only official `sfyg_robust_5000_gpu1_20261027_131013/model_5000.pt` (SHA256
  `09874b232d6f0b5834724129b24b4a307b84d9395aa408b6440b702ac9266114`), or its verified export.
- Frozen actor and encoder; no low-level parameters in teacher optimizer.
- Physical 0.5 kg payload; 5 ms physics, 20 ms high-level control; fixed two-physics-step actuator delay.
- Actor147 = 8 frames of six arm positions relative to carry, six velocities,
  six submitted target offsets, plus current privileged external Fx/Fy/Mz divided by 40/40/10.
  Target history records the bounded/slew-limited setpoint submitted to the actuator;
  the actuator's two-step delay remains part of the plant, not hidden by zero history.
- Critic177 adds existing gripper/payload privileged state. Raw action9 = physical
  vx/vy/wz plus six arm offsets in radians. All nine channels execute.
- Base limits ±[0.3,0.15,0.4]; arm offsets ±0.15 rad by default, target slew ≤0.4 rad/s,
  constrained by simulator soft joint limits with 0.01 rad margin. Fingers remain held.
- Fresh teacher; legacy teacher/student checkpoints are incompatible. No estimator is trained here.
- 20 s episodes: zero-command/carry settling 3 s, external wrench rises 2 s,
  holds 8 s, falls 2 s, then zero wrench to 20 s. Actor remains active during release.
- Random base-frame payload-COM external Fx/Fy/Mz in ±[8 N,4 N,1 Nm], 20% zero episodes.
  Force and torque are transformed separately into payload coordinates every physics step.
- This restores active-arm execution/history and planar action channels, but deliberately uses
  bounded TRON2 excursions, conservative forces and adapted squared tracking rewards. It does
  NOT claim exact PAINT reward, workspace, force distribution or full-body compliance reproduction.

## Validation sequence

1. `probe_sfyg_active_arm.py`: exported real low policy in MuJoCo, 56 x 20 s cases.
2. Isaac `--mode probe`: same held/individual/combined trajectories, all seven signed base commands,
   by default 3 seeds x 4 envs. Logs terminal samples before reset.
3. `--mode smoke --max_iterations 2 --num_envs 4`: bounded developer PPO check, never an accepted teacher.
4. Production training requires matching complete passing Isaac probe and implementation hashes.
   The shell pipeline stops on probe failure. Do not edit the report to pass.
5. `--mode eval --teacher_checkpoint ...`: zero/positive/negative force and yaw cases; inspect release
   and force tracking, not just physical survival. Exports are RAW actors plus execution manifest.
   They cannot be inserted into the old fixed-arm MuJoCo demo or hardware runner.

Probe gates: no failure over 1000 steps; tilt <15 deg; maximum arm target tracking error <0.12 rad;
actual excursion >0.03 rad for moving-arm cases; velocity RMSE <[0.1,0.1,0.2]; mean progress
exceeds half commanded nonzero-axis speed; final 2 s velocity RMS <[0.05,0.05,0.1].
These are simulation readiness gates, not real-robot safety certification or precise tracking acceptance.

## Local measured result (2026-11-26)

Official export, MuJoCo 3.12.0, 0.15 rad arm amplitude, 0.2 Hz, 0.5 kg:
56 cases completed; 48 passed. Maximum tilt 5.103 deg. Frozen weights unchanged.
All eight failures were negative yaw (-0.3 rad/s): actual mean about -0.016 rad/s,
including the held-arm control. This is a low-level/transfer limitation, not evidence
that active arm motion destabilized the robot. Positive forward .2 m/s achieved about .17 m/s.
An additional .1 m/s lateral probe achieved only .035 m/s even with held arm;
the declared .15 m/s lateral cases passed. Low-speed tracking remains a limitation.
Full planar adaptation is NOT accepted by this MuJoCo result. Confirm Isaac before long training.

Local Isaac Sim 4.5 validation completed with four environments: 200 physics-control steps
including active arm targets after settling, nonzero executed-target history, isolated partial
reset, then two real PPO updates and checkpoint writes. `completion.json` confirms frozen
weights and source-core hashes. This is an integration smoke test, not the full Isaac probe.
Four new contract/action/gate tests and twelve legacy teacher regressions passed.

The server shell runs probe -> active-motion/PPO smoke -> production training, and checks
completion artifacts between processes (Kit can terminate before normal Python error propagation).

## Server

Set `PROFILE=longitudinal` on the shell launcher for the forward/backward
experiment. The default `omni` selects the seven-command planar experiment.
Use a fresh RUN for each launch. The longitudinal Isaac probe tests zero and
±0.2 m/s with all eight arm patterns, 3 seeds × 4 environments. Each moving
case ramps its command back to zero and checks actual terminal velocity.
Training samples signed base-frame Fx uniformly in ±8 N with an additional
20% probability of zero, projects the executed base action onto vx, and keeps
all six arm targets active. Each full episode includes force release and a
stationary reference while the teacher still controls vx and the arm.
The launcher automatically evaluates the final longitudinal checkpoint on
0, ±4 and ±8 N. Read `eval/evaluation.json` for signed plateau velocity,
force tracking RMSE, final vx and command RMS, and the release gate per case.
The report is bound to the experiment profile and frozen checkpoint.

```bash
cd ~/workspace/isaaclab_tron2/TRON2_WholeBody_LAB
conda activate limx
git fetch origin
git switch paint-teacher-guide
git pull --ff-only origin paint-teacher-guide
export LOW="$PWD/logs/rsl_rl/sfyg_robust_5000_gpu1_20261027_131013/model_5000.pt"
export RUN="logs/rsl_rl/sfyg_active_teacher_$(date +%Y%m%d_%H%M%S)"
mkdir -p logs/rsl_rl
printf '%s\n' "$RUN" > logs/rsl_rl/latest_sfyg_active_teacher.txt
nohup env LIVESTREAM=0 LOW="$LOW" RUN="$RUN" DEVICE=cuda:0 NUM_ENVS=512 ITERATIONS=5000 \
  bash scripts/rsl_rl/train_sfyg_active_teacher.sh > "${RUN}.console.log" 2>&1 < /dev/null &
echo "PID=$! RUN=$RUN"
tail -f "${RUN}.console.log"
```

This first runs the adaptation probe; training starts only if its gates pass. If Isaac
confirms the negative-yaw failure, stop to choose a restricted task or a separate low-level
capability investigation; do not silently change robust_5000 or declare full PAINT reproduced.

After training:

```bash
RUN=$(cat logs/rsl_rl/latest_sfyg_active_teacher.txt)
python -u scripts/rsl_rl/train_sfyg_active_teacher.py --mode eval \
  --low_checkpoint "$LOW" --teacher_checkpoint "$RUN/train/model_5000.pt" \
  --num_envs 4 --episodes 3 --headless --device cuda:0 \
  --output_dir "$RUN/eval_$(date +%Y%m%d_%H%M%S)"
```
