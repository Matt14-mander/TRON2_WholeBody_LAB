"""Opt-in SFYG motor lifecycle; default is NO motor output. Linux/Jetson terminal."""
import argparse
import json
from pathlib import Path
import queue
import signal
import sys
import threading
import time

import numpy as np

from shadow_sfyg_locomotion import Samples, Coordinates, subscribe
from sfyg_lifecycle import Lifecycle, CommandRejected, load_bundle, sdk_packet
from sfyg_arm_guard import ArmGuard
from sfyg_robot_cmd_log import RobotCmdLog
from sfyg_supported_prepare import SupportedPrepare, RECORDED, START_ENVELOPES, configuration


CHECKS = ("joint_mapping_checked", "arm_in_carry_pose_and_payload_0p5kg",
          "low_level_dev_mode", "gantry_and_emergency_stop_ready")
SUSPENDED_CHECKS = (
    "joint_mapping_checked", "imu_mapping_checked", "low_level_dev_mode",
    "drive_enable_semantics_confirmed", "exclusive_leg_control", "gantry_supports_full_weight",
    "feet_clear_entire_path", "emergency_stop_and_robot_timeout_verified", "arm_carry_verified",
)


class MotorLease:
    """Separate 200 Hz publisher. A stalled inference/logger cannot renew its lease.

    Best-effort host watchdog, NOT a replacement for robot-side command timeout
    or the physical emergency stop. SDK/network failure can prevent delivery.
    """
    def __init__(self, send, samples, coords, kd, clock=time.monotonic, arm_guard=None, *, recorder=None):
        if recorder is not None and send is not None:
            raise ValueError("A dry-run cannot have a hardware sender")
        if recorder is not None:
            send = make_sender(intercept=recorder.record)
        self.send, self.samples, self.coords, self.clock = send, samples, coords, clock
        self.recorder = recorder
        self.record_error = None
        self.arm_guard = arm_guard
        self.kd = list(kd)
        self.lock = threading.Lock()
        self.packet = None
        self.deadline = 0.
        self.fault = None
        self.armed = False
        self.joy_at = None
        self.closed = threading.Event()
        self.thread = None
        self.sent = 0

    def abort(self, reason):
        with self.lock:
            self.fault = self.fault or str(reason)

    def joystick(self, msg):
        try:
            buttons = list(msg.buttons)
            with self.lock:
                self.joy_at = self.clock()
            if len(buttons) < 6:
                self.abort("invalid joystick message")
            elif buttons[4] and (buttons[2] or buttons[0]):
                # Local app abort, never auto restart when the buttons are released.
                self.abort("remote L1+square/cross abort")
        except Exception as exc:
            self.abort(exc)

    def renew(self, packet, sample_time):
        with self.lock:
            if self.fault:
                return
            if self.clock()-sample_time > .04:
                self.fault = "inference exceeded fresh-sample deadline"
                return
            self.packet = {k: (list(v) if isinstance(v, list) else v) for k, v in packet.items()}
            self.deadline = sample_time+.06
            self.armed = True

    def pump(self):
        with self.lock:
            if not self.armed:
                return
            now = self.clock()
            if now > self.deadline:
                self.fault = self.fault or "motor lease expired"
            joy_at = self.joy_at
            packet = self.packet
        fresh = None
        try:
            if self.arm_guard:
                self.arm_guard.check()
            fresh = self.samples.snapshot(.04, .015)
            if fresh is None:
                self.abort("joint/IMU stale or skewed")
        except Exception as exc:
            self.abort(exc)
        with self.lock:
            fault = self.fault
        if fault is not None:
            packet = dict(q=packet["q"], kp=[0.]*10, kd=self.kd, state="FAULT")
        wire = sdk_packet(packet, self.coords)
        if self.recorder is not None:
            self.send(wire, fresh, packet["state"], fault, joy_at)
        else:
            self.send(wire)
            self.sent += 1

    def start(self):
        def loop():
            due = self.clock()
            while not self.closed.is_set():
                try:
                    self.pump()
                except Exception as exc:
                    self.abort(f"publisher: {exc}")
                    if self.recorder is not None:
                        self.record_error = f"dry-run publisher: {exc}"
                        return
                due += .005
                if self.clock()-due > .02:
                    self.abort("publisher scheduling deadline")
                    due = self.clock()
                self.closed.wait(max(0., due-self.clock()))
        self.thread = threading.Thread(target=loop, name="sfyg_motor_watchdog", daemon=True)
        self.thread.start()

    def close(self):
        # Continue best-effort damping for one second after a fault/interrupt.
        if self.armed:
            self.abort("shutdown damping")
            time.sleep(1.)
        self.closed.set()
        if self.thread:
            self.thread.join(timeout=2. if self.recorder is None else None)


def make_sender(robot=None, *, intercept=None):
    """Pack once in SDK order. Bind exactly one destination before the loop starts."""
    if (robot is None) == (intercept is None):
        raise ValueError("Select exactly one RobotCmd destination")
    from limxsdk import datatypes
    publish = robot.publishRobotCmd if intercept is None else intercept
    def send(packet, *audit_context):
        msg = datatypes.RobotCmd()
        # Explicit TRON2 SDK wire fields; no parallel-joint conversion.
        msg.stamp = time.time_ns()
        msg.mode = [0]*10
        msg.parallel_solve_required = [False]*10
        msg.motor_names = [""]*10
        msg.q, msg.Kp, msg.Kd = packet["q"], packet["kp"], packet["kd"]
        msg.dq, msg.tau = [0.]*10, [0.]*10
        if publish(msg, *audit_context) is False:
            raise RuntimeError("SDK rejected motor command")
    return send


def validate_preflight(args, cfg):
    if not args.execute:
        return None
    if not args.preflight:
        raise ValueError("--execute requires a reviewed --preflight JSON")
    profile = json.loads(args.preflight.read_text(encoding="utf-8"))
    if getattr(args, "suspended_prepare", False):
        mass = profile.get("payload_mass_kg")
        missing = []
        if profile.get("policy_sha256") != cfg["policy_sha256"]:
            missing.append("policy_sha256: does not match bundle")
        if not isinstance(profile.get("operator"), str) or not profile["operator"].strip():
            missing.append("operator: enter actual operator name")
        for key in SUSPENDED_CHECKS:
            if profile.get(key) is not True:
                missing.append(f"{key}={profile.get(key)!r}: requires actual verification")
        if type(mass) not in (int, float) or mass not in (0, .5):
            missing.append(f"payload_mass_kg={mass!r}: enter actual 0 or 0.5 kg")
        if profile.get("quaternion_order") != "wxyz":
            missing.append("quaternion_order: expected raw SDK wxyz")
        if missing:
            raise ValueError("Suspended preflight incomplete (no motor output):\n  - "
                             + "\n  - ".join(missing)
                             + "\nDo not set checks true without verifying them.")
        Coordinates(args.preflight)
        return profile
    if (profile.get("policy_sha256") != cfg["policy_sha256"]
            or any(profile.get(key) is not True for key in CHECKS)
            or not str(profile.get("operator", "")).strip()):
        raise ValueError("Preflight incomplete; bare robot must remain read-only with this loaded policy")
    if profile.get("quaternion_order") not in ("xyzw", "wxyz"):
        raise ValueError("Preflight must explicitly review quaternion_order; old implicit mapping is not accepted")
    Coordinates(args.preflight)  # Validate before SDK initialization or any motor output.
    return profile


def run_preview(args):
    if args.preflight is None:
        raise ValueError("Suspended preview requires --preflight with a coordinate mapping")
    cfg = configuration(args.bundle_dir)
    coords = Coordinates(args.preflight)
    if coords.config.get("quaternion_order") != "wxyz":
        raise ValueError("Suspended preparation requires raw SDK wxyz")
    ctl = SupportedPrepare(cfg)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out/"interface.json").write_text(json.dumps(dict(
        profile=coords.config, policy_inference=False, motor_output=False,
        recorded_start=RECORDED.tolist(), default=ctl.default.tolist(),
        start_envelopes=[dict(name=n, q_rad=q.tolist(), radius_rad=r)
                         for n, q, r in START_ENVELOPES],
        hardware_validated=False), indent=2), encoding="utf-8")
    samples = Samples()
    start = due = None
    last_stamp = None
    frames = 0
    reason = "completed"
    try:
        robot = subscribe(args.robot_ip, samples)  # Keep the SDK subscription owner alive.
        waiting = time.monotonic()
        with (out/"steps.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
            while True:
                now = time.monotonic()
                sample = samples.snapshot(.04, .015)
                if sample is None:
                    if start is not None or now-waiting > 12:
                        raise RuntimeError("Missing fresh joint/IMU")
                    time.sleep(.002)
                    continue
                if start is None:
                    start = due = now
                if now-due > .03:
                    raise RuntimeError("Control deadline missed")
                _, joint, imu = sample
                stamp = joint[0], imu[0]
                if last_stamp and (stamp[0] == last_stamp[0] or stamp[1] == last_stamp[1]):
                    raise RuntimeError("Duplicate joint/IMU sample")
                last_stamp = stamp
                q, dq, _, gravity = coords.convert(joint, imu)
                packet = ctl.tick(now-start, q, dq, gravity)
                stream.write(json.dumps(dict(time_s=now-start, state=ctl.state, q=q.tolist(), dq=dq.tolist(),
                    joint_stamp=joint[0], sdk_tau_est_nm=joint[4] if len(joint) > 4 else None,
                    gravity=gravity.tolist(), packet=packet, motor_output=False), allow_nan=False)+"\n")
                frames += 1
                if ctl.state == "FAULT":
                    raise RuntimeError(ctl.reason)
                if now-start >= 10:
                    preview = ctl.preview(q, dq, gravity)
                    (out/"preview.json").write_text(json.dumps(preview, indent=2), encoding="utf-8")
                    print("[PREVIEW]", json.dumps(preview), flush=True)
                    break
                due += .02
                time.sleep(max(0., due-time.monotonic()))
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (out/"summary.json").write_text(json.dumps(dict(
            reason=reason, state=ctl.state, frames=frames, policy_calls=0,
            motor_output=False, events=ctl.events, hardware_validated=False), indent=2), encoding="utf-8")


def run(args):
    dry_run = getattr(args, "dry_run", False)
    if dry_run and (args.execute or getattr(args, "preview_suspended", False)):
        raise ValueError("--dry-run is exclusive with --execute and --preview-suspended")
    if getattr(args, "preview_suspended", False):
        if args.execute:
            raise ValueError("Suspended preview cannot enable motor execution")
        return run_preview(args)
    cfg, policy = load_bundle(args.bundle_dir)
    profile = validate_preflight(args, cfg)
    arm_path = getattr(args, "arm_status_file", None)
    if args.execute and arm_path is None:
        raise ValueError("--execute requires --arm_status_file with a live arm HOLD status on this host")
    arm_guard = ArmGuard(arm_path, cfg["policy_sha256"]) if arm_path else None
    if args.execute:
        arm_guard.check()
    coords = Coordinates(args.preflight)
    suspended = SupportedPrepare(cfg) if getattr(args, "suspended_prepare", False) else None
    allow_policy = not args.execute or suspended is None or profile["payload_mass_kg"] == .5
    ctl = Lifecycle(cfg, policy, suspended=suspended, allow_policy=allow_policy)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out/"interface.json").write_text(json.dumps(dict(
        policy_sha256=cfg["policy_sha256"], checkpoint=cfg["checkpoint_path"],
        motor_output=args.execute, dry_run=dry_run, robot_ip=args.robot_ip,
        preflight=profile, coordinates=coords.config,
        coordinate_source=str(args.preflight or "identity_unverified"),
        policy_period_s=.02, publisher_period_s=.005, host_lease_s=.06,
        previous_action="requested action after startup blend, before torque projection; raw actor in steady policy",
        prepare_target=ctl.default.tolist(), suspended_prepare=suspended is not None,
        policy_handoff_allowed=allow_policy, hardware_acceptance=False), indent=2), encoding="utf-8")
    if dry_run:
        with (out/"robot_cmd.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
            recorder = RobotCmdLog(stream, coords, ctl.effort)
            return run_connected(args, ctl, coords, None, recorder)
    return run_connected(args, ctl, coords, arm_guard, None)


def run_connected(args, ctl, coords, arm_guard, recorder):
    out = args.output_dir
    samples = Samples()
    robot = subscribe(args.robot_ip, samples)
    lease = None
    if recorder is not None:
        lease = MotorLease(None, samples, coords, ctl.kd, recorder=recorder)
    elif args.execute:
        lease = MotorLease(make_sender(robot), samples, coords, ctl.kd, arm_guard=arm_guard)
    if lease:
        if robot.subscribeSensorJoy(lease.joystick) is False:
            if args.execute:
                raise RuntimeError("SDK joystick subscription failed")
            print("[DRY-RUN] SDK joystick subscription failed; remote age will be unavailable.", flush=True)
    commands = queue.Queue()
    def read_commands():
        try:
            for line in sys.stdin:
                commands.put(line.strip())
        finally:
            if lease:
                lease.abort("terminal EOF")
            commands.put("abort")
    threading.Thread(target=read_commands, daemon=True).start()
    # SIGINT is an emergency damping request, not a normal stand-preserving stop.
    def interrupt(signum, frame):
        if lease:
            lease.abort(f"signal {signum}")
        commands.put("abort")
    old_handlers = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    print("[SFYG] motor_output=", args.execute, "output=", out, flush=True)
    if recorder is not None:
        print("[DRY-RUN] Intercepting RobotCmd; zero hardware publishes. Log:", out/"robot_cmd.jsonl", flush=True)
    prepare_command = "prepare suspended" if ctl.suspended is not None else "prepare supported"
    print(f"Commands (Enter): {prepare_command} | start grounded | vx 0.15 | stop | release supported | abort | quit", flush=True)
    print("WAIT sends no motor commands. Remote L1+square/cross aborts; terminal stop ramps to zero policy.", flush=True)
    start_wait = time.monotonic()
    start = last_stamp = due = None
    frames, reason, last_status = 0, "completed", None
    try:
        if lease:
            lease.start()
        with (out/"steps.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
            while True:
                sample = samples.snapshot(.04, .015)
                now = time.monotonic()
                if lease and lease.fault:
                    raise RuntimeError(lease.fault)
                if sample is None:
                    if start is not None or now-start_wait > 12:
                        raise RuntimeError("Missing fresh joint/IMU data")
                    time.sleep(.002)
                    continue
                if start is None:
                    start = due = now
                if now-due > .03:
                    raise RuntimeError("50 Hz inference scheduling deadline missed")
                _, joint, imu = sample
                stamp = (joint[0], imu[0])
                if last_stamp and (stamp[0] == last_stamp[0] or stamp[1] == last_stamp[1]):
                    raise RuntimeError("Duplicate joint/IMU sample across policy ticks")
                last_stamp = stamp
                q, dq, angular, gravity = coords.convert(joint, imu)
                event = request = None
                input_line = commands.get_nowait() if not commands.empty() else ""
                if input_line == "quit":
                    if ctl.state == "WAIT":
                        break
                    print("While suspended: release from HOLD/PAUSED with support. During policy: stop, wait ZERO, then release supported.", flush=True)
                elif input_line:
                    mapping = {"prepare supported": "prepare_supported", "prepare suspended": "prepare_suspended",
                               "start grounded": "start_grounded", "stop": "stop",
                               "release supported": "release_supported", "abort": "abort"}
                    if input_line.startswith("vx "):
                        try:
                            request = [float(input_line.split()[1]), 0., 0.]
                        except (ValueError, IndexError):
                            print("Expected vx 0..0.20", flush=True)
                    else:
                        event = mapping.get(input_line)
                        if event is None:
                            print("Unknown command", flush=True)
                if args.execute and event in {"prepare_supported", "prepare_suspended", "start_grounded"}:
                    arm_guard.check()
                rejected = None
                try:
                    packet = ctl.tick(now-start, q, dq, angular, gravity, event, request)
                except CommandRejected as exc:
                    rejected = str(exc)
                    print("[REJECTED]", rejected, flush=True)
                    packet = ctl.tick(now-start, q, dq, angular, gravity)
                if lease and ctl.state != "WAIT":
                    lease.renew(packet, now)
                if recorder is not None:
                    recorder.display(now)
                status = (ctl.state, ctl.ready)
                if status != last_status:
                    print(f"[STATE] {ctl.state} preparation_settled={ctl.ready}", flush=True)
                    last_status = status
                stream.write(json.dumps(dict(time_s=now-start, state=ctl.state, ready=ctl.ready,
                    event=input_line, rejected=rejected, joint_stamp=joint[0], imu_stamp=imu[0], q=q.tolist(), dq=dq.tolist(),
                    sdk_tau_est_nm=joint[4] if len(joint) > 4 else None,
                    gravity=gravity.tolist(), angular=angular.tolist(), command=ctl.command.tolist(),
                    raw_action=ctl.raw.tolist(), applied_action=ctl.previous.tolist(), packet=packet,
                    observation=None if ctl.obs is None else ctl.obs.tolist(),
                    history=None if ctl.hist is None else ctl.hist.tolist(),
                    motor_output=args.execute), allow_nan=False)+"\n")
                frames += 1
                if ctl.state == "FAULT":
                    raise RuntimeError(ctl.reason)
                if ctl.state == "DONE":
                    break
                due += .02
                time.sleep(max(0., due-time.monotonic()))
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"
        ctl.fault(reason, 0. if start is None else time.monotonic()-start)
        if lease:
            lease.abort(reason)
        raise
    finally:
        if lease:
            lease.close()
            if lease.record_error:
                reason = lease.record_error
                ctl.fault(reason, 0. if start is None else time.monotonic()-start)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        summary = dict(completed=reason == "completed", state=ctl.state, reason=reason, frames=frames,
                       motor_output=args.execute, events=ctl.events, hardware_acceptance=False,
                       publish_count=0 if lease is None else lease.sent,
                       watchdog_reason=None if lease is None or lease.fault == "shutdown damping" else lease.fault)
        if recorder is not None:
            summary.update(dry_run=True, **recorder.summary())
        (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[SUMMARY]", summary, flush=True)
    if lease and lease.record_error:
        raise RuntimeError(lease.record_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--robot_ip", default="10.192.1.2")
    parser.add_argument("--preflight", type=Path, help="Coordinates for preview; reviewed hardware checks for execution")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Enable motor publishing AFTER explicit prepare command")
    mode.add_argument("--dry-run", action="store_true",
                      help="Intercept and record final SDK RobotCmd messages at the publisher; zero motor output")
    mode.add_argument("--preview-suspended", action="store_true",
                      help="Collect 10 seconds of feedback, write the suspended preview, and exit")
    parser.add_argument("--arm_status_file", type=Path, help="Required for execute: live same-host arm HOLD heartbeat")
    parser.add_argument("--suspended-prepare", action="store_true",
                        help="Start with the feet-clear suspended preparation sequence")
    args = parser.parse_args()
    if args.preview_suspended and args.preflight is None:
        parser.error("--preview-suspended requires --preflight with a coordinate mapping")
    if not args.execute:
        run(args)
        return

    import fcntl
    lock_path = Path.home() / "sfyg_shadow/run/supported_prepare.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "A local SFYG leg publisher is already running.\n")
        run(args)


if __name__ == "__main__":
    main()
