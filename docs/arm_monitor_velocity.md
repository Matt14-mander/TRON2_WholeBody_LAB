# PIPER X arm monitor velocity feedback

The receive-only monitor uses motor speed for initial settling. Once HOLD is
established, raw speed, spike counts, and the trailing 200 ms mean are telemetry.
The status file identifies this behavior with `velocity_rule="initial_settling_only"`.
Joint position error, CAN feedback integrity, driver status, enable and CAN/J mode
continue to determine whether the carry pose is valid.

## Commissioning record, 2026-11-25 (superseded thresholds)

This is a receive-only monitor change, not arm motion control or policy training.
Jetson SDK fc8d280 decodes the signed big-endian high-speed velocity as raw *
0.001, exposed by get_motor_states as motor speed in rad/s. We keep that scale.
The output-shaft interpretation remains unconfirmed; no guessed gear ratio is
applied. The legacy status field dq_sdk_rad is retained for compatibility, but
new diagnostic fields explicitly say motor_velocity_rad_s.

Each of the six channels processes every new CAN velocity frame, including
frames between heartbeat ticks. Identical timestamps are not counted twice;
conflicting values, backwards timestamps, or gaps over 150 ms fault. Existing
CAN validation and snapshot freshness checks remain active.

The candidate evaluated on November 25 replaced the aggregate three-bad-polls rule with a separate
200 ms trailing mean absolute speed per channel. Integration uses the previous
sample held until the next CAN timestamp. Missing startup history contributes
zero; initial HOLD still requires two seconds of quiet settling. A mean >=
0.05 rad/s faults, as does any raw magnitude >=0.5 rad/s immediately. Absolute
values prevent signed cancellation. This intentionally changes low-speed fault
latency: a sustained 0.06 rad/s is detected within 180 ms at 100 Hz. Sparse
subthreshold-energy bursts can be tolerated; this is not equivalent to the old
rule and is not a certified safety function. Position error, enable, J mode,
driver faults, finite values, bridge exclusivity and scheduling checks remain.

Replay of the supplied 20 s recording (12,000 velocity frames): old rule faults
at all five polling phases; new rule has no faults. Maximum mean magnitude is
0.0351923 rad/s on J5. This does NOT establish that the raw spikes are harmless
or that unchanged position values prove physical immobility.

Offline reproduction:

```bash
python3 scripts/hardware/replay_arm_velocity.py \
  ~/sfyg_shadow/logs/arm_feedback_20261125_200644.jsonl \
  --output ~/sfyg_shadow/logs/arm_velocity_replay.json
```

The monitor prints a unique arm_monitor_<session>.jsonl
path alongside the status file, containing all raw velocity frames, timestamps,
mean magnitudes, faults and 50 Hz position/state snapshots. Stop with Ctrl+C
while legs are not executing; it invalidates the heartbeat, not arm control.
Persistent oscillation or faults require diagnosis, not threshold inflation.
