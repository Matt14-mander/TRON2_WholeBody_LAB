import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/hardware"))
import sfyg_lifecycle as core
import run_sfyg_lifecycle as hardware
from sfyg_supported_prepare import SupportedPrepare, RECORDED


class ConstantPolicy(torch.nn.Module):
    def __init__(self, value=.4):
        super().__init__()
        self.value = value

    def forward(self, obs, history, command):
        return torch.full((1, 10), self.value)


def config():
    return dict(defaults=[0.]*10, actuators=[dict(kp=100., kd=5., effort=40.)]*10,
                gait=[.8, .5, .5, .2], physics_dt=.005, decimation=4,
                policy_sha256=core.POLICY_SHA, checkpoint_path="test",
                terms=[dict(name=n, width=w, scale=None, clip=None)
                       for n, w in zip(core.TERM_NAMES, core.WIDTHS)])


class LifecycleTest(unittest.TestCase):
    def test_optional_feedback_torque_is_copied_with_its_joint_sample(self):
        samples = hardware.Samples()
        msg = SimpleNamespace(stamp=1, q=[0.]*10, dq=[0.]*10, tau=list(range(10)))
        samples.joint(msg)
        msg.tau[4] = 99
        self.assertEqual(samples.data["joint"][4], tuple(range(10)))
        for bad in (None, [1.]*9, [float("nan")]*10, [float("inf")]*10):
            msg.stamp += 1
            msg.tau = bad
            samples.joint(msg)
            self.assertEqual(samples.data["joint"][0], msg.stamp)
            self.assertIsNone(samples.data["joint"][4])
        del msg.tau
        msg.stamp += 1
        samples.joint(msg)
        self.assertIsNone(samples.data["joint"][4])
        self.assertIsNone(samples.error)

    def test_sender_populates_tron2_fields_each_publish(self):
        class RobotCmd:
            __slots__ = ("stamp", "mode", "parallel_solve_required", "motor_names",
                         "q", "dq", "tau", "Kp", "Kd")

        sent = []
        robot = SimpleNamespace(publishRobotCmd=lambda msg: sent.append(msg))
        fake_sdk = SimpleNamespace(datatypes=SimpleNamespace(RobotCmd=RobotCmd))
        packet = dict(q=list(np.arange(10)*.01), kp=[20.]*10, kd=[2.]*10)
        with patch.dict(sys.modules, {"limxsdk": fake_sdk}), \
             patch.object(hardware.time, "time_ns", side_effect=[100, 200]):
            send = hardware.make_sender(robot)
            send(packet)
            send(dict(packet, kp=[0.]*10))  # Fault damping uses the same sender.
        self.assertEqual([m.stamp for m in sent], [100, 200])
        for m in sent:
            self.assertEqual(m.mode, [0]*10)
            self.assertTrue(all(type(v) is int for v in m.mode))
            self.assertEqual(m.parallel_solve_required, [False]*10)
            self.assertEqual(m.motor_names, [""]*10)
            self.assertEqual(m.q, packet["q"])
            self.assertEqual(m.dq, [0.]*10)
            self.assertEqual(m.tau, [0.]*10)
            self.assertEqual(m.Kd, packet["kd"])
        self.assertEqual(sent[0].Kp, [20.]*10)
        self.assertEqual(sent[1].Kp, [0.]*10)

    def test_sender_rejected_command_raises(self):
        fake_sdk = SimpleNamespace(datatypes=SimpleNamespace(RobotCmd=SimpleNamespace))
        robot = SimpleNamespace(publishRobotCmd=lambda msg: False)
        with patch.dict(sys.modules, {"limxsdk": fake_sdk}):
            with self.assertRaisesRegex(RuntimeError, "SDK rejected"):
                hardware.make_sender(robot)(dict(q=[0.]*10, kp=[0.]*10, kd=[2.]*10))

    def setUp(self):
        self.ctl = core.Lifecycle(config(), ConstantPolicy())
        self.now = -.02

    def tick(self, event=None, request=None, q=None):
        self.now += .02
        return self.ctl.tick(self.now, np.zeros(10) if q is None else q, np.zeros(10),
                             np.zeros(3), [0., 0., -1.], event, request)

    def ready(self):
        self.tick("prepare_supported")
        for _ in range(360):
            self.tick()
        self.assertTrue(self.ctl.ready)

    def policy(self):
        self.ready()
        self.tick("start_grounded")
        for _ in range(20):
            self.tick()
        self.assertEqual(self.ctl.state, "POLICY")

    def test_captured_pose_no_initial_target_jump(self):
        q = np.arange(10)*.03
        p = self.tick("prepare_supported", q=q)
        np.testing.assert_equal(p["q"], q)
        np.testing.assert_equal(p["kp"], np.zeros(10))

    def test_deep_fold_is_refused_before_arming(self):
        with self.assertRaisesRegex(ValueError, "deep-fold"):
            self.tick("prepare_supported", q=np.full(10, -2.))
        self.assertEqual(self.ctl.state, "WAIT")

    def test_start_gate_history_and_steady_policy(self):
        with self.assertRaises(ValueError):
            self.tick("start_grounded")
        self.ready()
        p = self.tick("start_grounded")
        np.testing.assert_equal(p["q"], np.zeros(10))
        np.testing.assert_equal(self.ctl.hist, [self.ctl.obs]*10)
        previous = self.ctl.previous.copy()
        self.tick()
        np.testing.assert_allclose(self.ctl.obs[26:36], previous)
        for _ in range(20):
            self.tick()
        np.testing.assert_allclose(self.ctl.target, .1)
        np.testing.assert_allclose(self.ctl.previous, .4)
        self.assertGreater(self.ctl.obs[36], 0.)  # clock continues at zero velocity

    def test_stop_blend_does_not_jump_to_full_action(self):
        self.ready()
        self.tick("start_grounded")
        self.tick("stop")
        self.assertEqual(self.ctl.state, "BLEND")
        self.assertLess(max(self.ctl.previous), .01)
        for _ in range(20):
            self.tick()
        self.assertEqual(self.ctl.state, "STOPPING")

    def test_start_rechecks_current_pose(self):
        self.ready()
        with self.assertRaises(ValueError):
            self.tick("start_grounded", q=np.ones(10)*.2)
        self.assertEqual(self.ctl.state, "READY")

    def test_ramp_stop_release(self):
        self.policy()
        self.tick(request=[.2, 0, 0])
        for _ in range(110):
            self.tick()
        self.assertAlmostEqual(float(self.ctl.command[0]), .2, places=6)
        with self.assertRaises(ValueError):
            self.tick("release_supported")
        self.tick("stop")
        for _ in range(220):
            p = self.tick()
        self.assertEqual(self.ctl.state, "ZERO")
        self.assertGreater(min(p["kp"]), 0.)  # stop preserves policy support
        p = self.tick("release_supported")
        np.testing.assert_allclose(p["q"], self.ctl.target)
        gains = []
        for _ in range(160):
            p = self.tick()
            gains.append(p["kp"][0])
        self.assertEqual(self.ctl.state, "DONE")
        self.assertTrue(np.all(np.diff(gains) <= 1e-10))
        np.testing.assert_equal(p["kp"], np.zeros(10))

    def test_deadline_fault_latches(self):
        self.policy()
        self.now += .1
        p = self.tick()
        self.assertEqual(self.ctl.state, "FAULT")
        np.testing.assert_equal(p["kp"], np.zeros(10))
        self.tick()
        self.assertEqual(self.ctl.state, "FAULT")

    def test_bad_command_can_retry_without_losing_balance_controller(self):
        self.policy()
        when = self.now+.02
        values = (when, np.zeros(10), np.zeros(10), np.zeros(3), [0,0,-1])
        with self.assertRaises(core.CommandRejected):
            self.ctl.tick(*values, requested=[.3,0,0])
        p = self.ctl.tick(*values)
        self.assertEqual(self.ctl.state, "POLICY")
        self.assertGreater(min(p["kp"]), 0)

    def test_deadline_cannot_be_overridden_by_start(self):
        self.ready()
        self.now += .1
        p = self.tick("start_grounded")
        self.assertEqual(self.ctl.state, "FAULT")
        np.testing.assert_equal(p["kp"], np.zeros(10))

    def test_bad_inference_and_torque_projection(self):
        self.policy()
        self.ctl.policy = ConstantPolicy(1000.)
        p = self.tick()
        np.testing.assert_allclose(p["q"], .4)
        np.testing.assert_allclose(self.ctl.previous, 1000.)  # source keeps pre-effort-limit action
        self.ctl.policy = ConstantPolicy(float("nan"))
        p = self.tick()
        self.assertEqual(self.ctl.state, "FAULT")
        np.testing.assert_equal(p["kp"], np.zeros(10))

    def suspended_hold(self, allow_policy=True):
        cfg = config()
        cfg["defaults"][2], cfg["defaults"][7] = -np.pi, np.pi
        policy = ConstantPolicy()
        self.ctl = core.Lifecycle(cfg, policy, suspended=SupportedPrepare(cfg), allow_policy=allow_policy)
        q = RECORDED.copy()
        start = self.tick("prepare_suspended", q=q)
        np.testing.assert_array_equal(start["q"], q)
        np.testing.assert_array_equal(start["kp"], np.zeros(10))
        while self.ctl.state != "HOLD" and self.now < 21.:
            packet = self.tick(q=q)
            q = np.asarray(packet["q"])
        self.assertEqual(self.ctl.state, "HOLD")
        self.assertEqual(self.ctl.step, 0)
        return q, packet

    def test_suspended_handoff_until_zero_policy(self):
        q, hold = self.suspended_hold()
        for event, position in (("prepare_supported", q), ("start_grounded", q+.10)):
            when = self.now+.02
            with self.assertRaises(core.CommandRejected):
                self.ctl.tick(when, position, np.zeros(10), np.zeros(3), [0., 0., -1.], event)
            hold = self.tick(q=q)
        first = self.tick("start_grounded", q=q)
        self.assertEqual(first, dict(hold, state="BLEND"))
        self.assertEqual(self.ctl.step, 0)
        self.tick(q=q)
        self.assertEqual(self.ctl.step, 1)
        np.testing.assert_array_equal(self.ctl.hist, [self.ctl.obs]*10)
        for _ in range(19):
            self.tick(q=q)
        self.assertEqual(self.ctl.state, "POLICY")
        np.testing.assert_array_equal(self.ctl.command, np.zeros(3))

    def test_suspended_without_payload_can_hold_and_release_only(self):
        q, _ = self.suspended_hold(allow_policy=False)
        self.assertIs(json.loads(json.dumps({"ready": self.ctl.ready}))["ready"], True)
        self.tick(q=q + .09)
        self.assertEqual(self.ctl.state, "HOLD")
        self.assertIs(json.loads(json.dumps({"ready": self.ctl.ready}))["ready"], False)
        with self.assertRaisesRegex(core.CommandRejected, "0.5 kg"):
            self.ctl.tick(self.now+.02, q, np.zeros(10), np.zeros(3), [0., 0., -1.], "start_grounded")
        self.tick("release_supported", q=q)
        for _ in range(160):
            packet = self.tick(q=q)
        self.assertEqual(self.ctl.state, "DONE")
        self.assertEqual(self.ctl.step, 0)
        np.testing.assert_array_equal(packet["kp"], np.zeros(10))

    def test_suspended_handoff_cannot_bypass_deadline(self):
        q, _ = self.suspended_hold()
        self.now += .1
        packet = self.tick("start_grounded", q=q)
        self.assertEqual(self.ctl.state, "FAULT")
        self.assertEqual(self.ctl.step, 0)
        np.testing.assert_array_equal(packet["kp"], np.zeros(10))

    def test_inverse_coordinates_and_gain_order(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"coords.json"
            path.write_text(json.dumps(dict(sdk_names=core.LEG_NAMES[::-1],
                zero_rad=list(np.arange(10)*.1), sign=[-1]*10, imu_to_base=np.eye(3).tolist())))
            coords = core.Coordinates(path)
            q = np.arange(10)*.2
            packet = core.sdk_packet(dict(q=q, kp=np.arange(10)+1, kd=np.arange(10)+11), coords)
            restored, *_ = coords.convert((0, 0, packet["q"], [0]*10), (0, 0, [1,0,0,0], [0]*3))
            np.testing.assert_allclose(restored, q)
            np.testing.assert_equal(packet["kp"], np.arange(10, 0, -1))


class HardwareTest(unittest.TestCase):
    def test_dry_run_intercepts_sdk_order_and_fault_damping_without_joy(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"coords.json"
            zeros = np.arange(10) * .03
            path.write_text(json.dumps(dict(sdk_names=core.LEG_NAMES[::-1], zero_rad=zeros.tolist(),
                                            sign=[-1]*10, imu_to_base=np.eye(3).tolist())))
            coords = core.Coordinates(path)
        stream = io.StringIO()
        limits = np.array([140, 140, 40, 140, 40]*2)
        log = hardware.RobotCmdLog(stream, coords, limits)
        q_now = np.linspace(-.4, .4, 10)
        dq_now = np.linspace(-.1, .1, 10)
        now = hardware.time.monotonic()
        joint = (123, now, q_now, dq_now)
        samples = SimpleNamespace(latest=lambda: (now, joint, None))
        packet = dict(q=np.arange(10)*.2, kp=np.arange(10)+100., kd=np.arange(10)+1., state="READY")
        fake_sdk = SimpleNamespace(datatypes=SimpleNamespace(RobotCmd=SimpleNamespace))
        with patch.dict(sys.modules, {"limxsdk": fake_sdk}):
            lease = hardware.MotorLease(None, samples, coords, [3.]*10, lambda: now, recorder=log)
            lease.pump()
            self.assertEqual(log.count, 0)  # WAIT
            lease.renew(packet, now)
            lease.pump()
            self.assertIsNone(lease.fault)
            samples.latest = lambda: None
            lease.pump()
            self.assertEqual(lease.sent, 0)
        active, damp = map(json.loads, stream.getvalue().splitlines())
        cmd = active["robot_cmd"]
        self.assertEqual(set(cmd), {"q","dq","tau","Kp","Kd","mode","stamp","motor_names","parallel_solve_required"})
        np.testing.assert_allclose(cmd["q"], (zeros - packet["q"])[::-1])
        np.testing.assert_equal(cmd["Kp"], packet["kp"][::-1])
        np.testing.assert_equal(cmd["Kd"], packet["kd"][::-1])
        expected = packet["kp"][::-1] * ((zeros-packet["q"])[::-1]-q_now) - packet["kd"][::-1]*dq_now
        np.testing.assert_allclose(active["tau_est_nm"], expected)
        np.testing.assert_allclose(active["q_now"], q_now)
        np.testing.assert_allclose(active["dq_now"], dq_now)
        np.testing.assert_equal(active["over_limit"], np.abs(expected) > limits[::-1])
        self.assertTrue(any(active["over_limit"]))
        self.assertIsNone(active["remote_age_s"])
        self.assertEqual(active["joint_stamp"], 123)
        self.assertEqual(damp["state"], "FAULT")
        self.assertEqual(damp["robot_cmd"]["Kp"], [0.]*10)
        self.assertIsNone(damp["tau_est_nm"])
        self.assertIsNone(damp["over_limit"])
        summary = log.summary()
        self.assertEqual(summary["intercept_count"], 2)
        self.assertEqual(summary["evaluated_count"], 1)
        self.assertEqual(summary["sdk_joint_names"], core.LEG_NAMES[::-1])
        np.testing.assert_equal(summary["effort_limit_nm"], limits[::-1])
        np.testing.assert_allclose(summary["peak_abs_tau_est_nm"], np.abs(expected))
        np.testing.assert_equal(summary["over_limit_count"], np.abs(expected) > limits[::-1])

    def test_dry_run_rejects_any_live_destination(self):
        with self.assertRaises(ValueError):
            hardware.make_sender(object(), intercept=lambda *args: None)
        with self.assertRaises(ValueError):
            hardware.MotorLease(lambda p: None, None, None, [], recorder=object())
        for other in ("--execute", "--preview-suspended"):
            cli = ["run", "--bundle_dir", "bundle", "--output_dir", "out", "--dry-run", other]
            with patch.object(sys, "argv", cli), patch.object(sys, "stderr", io.StringIO()), \
                 patch.object(hardware, "run") as run, self.assertRaises(SystemExit) as refused:
                hardware.main()
            self.assertEqual(refused.exception.code, 2)
            run.assert_not_called()

    def test_dry_run_cli_records_full_lifecycle_without_hardware_publish(self):
        # Drive the existing 50/200 Hz loops on a deterministic clock. The SDK
        # handle deliberately exposes only a subscription, never a publish method.
        clock = SimpleNamespace(t=0., lease=None)
        def start_publisher(lease):
            clock.lease = lease
            lease.clock = lambda: clock.t
        def advance(dt):
            end = clock.t + dt
            for _ in range(round(dt / .005)):
                clock.t += .005
                clock.lease.pump()
            clock.t = end
            clock.update(end)
        def subscribe(ip, samples):
            # Both streams advance every policy tick, with 60 ms age and 55 ms skew.
            def update(now):
                stamp = round(now * 1e9)
                samples.data["joint"] = (stamp, now-.060, [0.]*10, [0.]*10)
                samples.data["imu"] = (stamp, now-.005, [1,0,0,0], [0.]*3)
            clock.update = update
            update(clock.t)
            return robot
        commands = {0: "prepare supported", 365: "start grounded", 391: "stop",
                    605: "release supported"}
        def command():
            tick = round(clock.t / .02)
            return "abort" if tick > 800 else commands.get(tick, "")
        input_queue = SimpleNamespace(empty=lambda: False, get_nowait=command)
        robot = SimpleNamespace(subscribeSensorJoy=lambda callback: True)
        fake_sdk = SimpleNamespace(datatypes=SimpleNamespace(RobotCmd=SimpleNamespace))
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/"out"
            cli = ["run", "--dry-run", "--bundle_dir", d, "--output_dir", str(out)]
            with patch.object(sys, "argv", cli), patch.dict(sys.modules, {"limxsdk": fake_sdk}), \
                 patch.object(hardware, "load_bundle", return_value=(config(), ConstantPolicy())), \
                 patch.object(hardware, "subscribe", side_effect=subscribe), \
                 patch.object(hardware.MotorLease, "start", start_publisher), \
                 patch.object(hardware.time, "monotonic", lambda: clock.t), \
                 patch.object(hardware.time, "sleep", advance), \
                 patch.object(hardware.queue, "Queue", return_value=input_queue), \
                 patch.object(hardware.threading.Thread, "start", lambda thread: None):
                hardware.main()
            summary = json.loads((out/"summary.json").read_text())
            interface = json.loads((out/"interface.json").read_text())
            rows = [json.loads(s) for s in (out/"robot_cmd.jsonl").read_text().splitlines()]
        self.assertTrue(interface["dry_run"])
        self.assertTrue(summary["completed"])
        self.assertEqual(summary["state"], "DONE")
        self.assertFalse(summary["motor_output"])
        self.assertFalse(summary["hardware_acceptance"])
        self.assertEqual(summary["publish_count"], 0)
        self.assertEqual(summary["intercept_count"], len(rows))
        self.assertEqual(summary["evaluated_count"], len(rows))
        self.assertTrue(all(row["state_age_ms"] > 40 for row in rows))
        self.assertAlmostEqual(summary["intercept_rate_hz"], 200., places=3)
        states = {row["state"] for row in rows}
        self.assertTrue({"PREPARE","READY","BLEND","POLICY","STOPPING","ZERO","RELEASE","DAMP"} <= states)
        self.assertEqual(rows[-1]["fault"], "shutdown damping")
        self.assertEqual(rows[-1]["robot_cmd"]["Kp"], [0.]*10)
        self.assertTrue(all(row["remote_age_s"] is None for row in rows))

    def lease(self):
        self.now, self.sent = 1., []
        samples = SimpleNamespace(latest=lambda: True)
        lease = hardware.MotorLease(self.sent.append, samples, core.Coordinates(None), [5.]*10, lambda: self.now)
        return lease

    def test_unarmed_no_output_expiry_damps_and_cannot_rearm(self):
        lease = self.lease()
        lease.pump()
        self.assertEqual(self.sent, [])
        p = dict(q=[0.]*10, kp=[100.]*10, kd=[5.]*10)
        lease.renew(p, self.now)
        lease.pump()
        self.assertEqual(self.sent[-1]["kp"], [100.]*10)
        self.now += .061
        lease.pump()
        self.assertEqual(self.sent[-1]["kp"], [0.]*10)
        lease.renew(p, self.now)
        lease.pump()
        self.assertEqual(self.sent[-1]["kp"], [0.]*10)

    def test_sensor_and_inference_watchdogs(self):
        p = dict(q=[0.]*10, kp=[100.]*10, kd=[5.]*10)
        lease = self.lease()
        lease.renew(p, self.now)
        lease.samples.latest = lambda: None
        lease.pump()
        self.assertIn("Missing joint/IMU feedback", lease.fault)
        self.assertEqual(self.sent[-1]["kp"], [0.]*10)
        lease = self.lease()
        lease.renew(p, self.now-.041)
        self.assertIn("inference", lease.fault)

    def test_idle_joystick_and_latched_remote_abort(self):
        packet = dict(q=[0.]*10, kp=[100.]*10, kd=[5.]*10)
        for button in (0, 2):
            with self.subTest(button=button):
                lease = self.lease()
                lease.renew(packet, self.now)
                lease.pump()  # No joystick frame since startup.
                self.assertEqual(self.sent[-1]["kp"], packet["kp"])
                released = SimpleNamespace(buttons=[0]*6)
                lease.joystick(released)
                self.now += 12
                lease.renew(packet, self.now)
                lease.pump()
                self.assertIsNone(lease.fault)
                self.assertEqual(self.sent[-1]["kp"], packet["kp"])
                buttons = [0]*6
                buttons[button] = buttons[4] = 1
                lease.joystick(SimpleNamespace(buttons=buttons))
                lease.joystick(released)
                lease.renew(packet, self.now)
                lease.pump()
                self.assertIn("abort", lease.fault)
                self.assertEqual(self.sent[-1]["kp"], [0.]*10)

    def test_execute_prepare_with_no_remote_frames(self):
        for mode, pose, expected in (("supported", [0.]*10, "PREPARE"),
                                     ("suspended", RECORDED, "CAPTURE")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                cfg = config()
                suspended = SupportedPrepare(cfg) if mode == "suspended" else None
                ctl = core.Lifecycle(cfg, ConstantPolicy(), suspended=suspended)
                lines = iter(["prepare " + mode, "abort"])
                inputs = SimpleNamespace(empty=lambda: False, get_nowait=lambda: next(lines))
                robot = SimpleNamespace(subscribeSensorJoy=lambda callback: True)
                ticks = iter([1, 2])
                def snapshot(*args):
                    stamp = next(ticks)
                    return 0, (stamp, 0, pose, [0.]*10), (stamp, 0, [1,0,0,0], [0.]*3)
                args = SimpleNamespace(robot_ip="test", execute=True, output_dir=Path(d))
                with patch.object(hardware, "subscribe", return_value=robot), \
                     patch.object(hardware, "make_sender", return_value=lambda wire: None), \
                     patch.object(hardware.Samples, "latest", snapshot), \
                     patch.object(hardware.queue, "Queue", return_value=inputs), \
                     patch.object(hardware.threading.Thread, "start"), \
                     patch.object(hardware.MotorLease, "close"), \
                     self.assertRaisesRegex(RuntimeError, "operator abort"):
                    hardware.run_connected(args, ctl, core.Coordinates(None), SimpleNamespace(check=lambda: None), None)
                self.assertEqual(ctl.events[0]["state"], expected)

    def test_no_execute_never_constructs_motor_sender(self):
        def connect(ip, samples):
            samples.joint(SimpleNamespace(stamp=1, q=[0]*10, dq=[0]*10))
            samples.imu(SimpleNamespace(stamp=1, quat=[1,0,0,0], gyro=[0]*3))
            return object()  # No publishRobotCmd or subscribeSensorJoy methods.
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(bundle_dir=Path(d), output_dir=Path(d)/"out",
                                   preflight=None, execute=False, robot_ip="test")
            with patch.object(hardware, "load_bundle", return_value=(config(), ConstantPolicy())), \
                 patch.object(hardware, "subscribe", connect), patch.object(sys, "stdin", io.StringIO("quit\n")), \
                 patch.object(hardware, "make_sender", side_effect=AssertionError("motor sender constructed")):
                hardware.run(args)
            result = json.loads((args.output_dir/"summary.json").read_text())
            self.assertFalse(result["motor_output"])
            self.assertEqual(result["publish_count"], 0)

    def test_second_execution_refused_before_starting_runner(self):
        def occupied(lock, flags):
            self.assertEqual(flags, 6)
            raise BlockingIOError

        cli = ["run_sfyg_lifecycle.py", "--bundle_dir", "bundle", "--output_dir", "out", "--execute"]
        fcntl_stub = SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=occupied)
        with tempfile.TemporaryDirectory() as d, patch.object(Path, "home", return_value=Path(d)), \
             patch.dict(sys.modules, {"fcntl": fcntl_stub}), patch.object(sys, "argv", cli), \
             patch.object(hardware, "run") as run, patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as refused:
                hardware.main()
            self.assertEqual(refused.exception.code, 1)
            run.assert_not_called()

    def test_execute_refuses_absent_arm_and_unverified_coordinates(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"preflight.json"
            profile = dict(policy_sha256=core.POLICY_SHA, operator="operator")
            profile.update({key: True for key in hardware.CHECKS})
            profile["arm_in_carry_pose_and_payload_0p5kg"] = False
            path.write_text(json.dumps(profile))
            args = SimpleNamespace(execute=True, preflight=path)
            with self.assertRaisesRegex(ValueError, "bare robot"):
                hardware.validate_preflight(args, config())


if __name__ == "__main__":
    unittest.main()
