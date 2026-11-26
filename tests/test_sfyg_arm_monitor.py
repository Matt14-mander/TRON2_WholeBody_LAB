import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/hardware"))
from monitor_sfyg_arm import Monitor, VelocityGuard
from sfyg_arm_guard import ArmGuard


class MonitorTests(unittest.TestCase):
    def test_settle_and_hold_loss(self):
        for fault in ("enable", "mode", "q", "dq_nan", "nan"):
            m = Monitor(np.zeros(6))
            self.assertFalse(m.tick(np.zeros(6), np.zeros(6), True, True, 0))
            self.assertTrue(m.tick(np.zeros(6), np.zeros(6), True, True, 2))
            q, dq = np.zeros(6), np.zeros(6)
            if fault == "q": q[2] = .041
            if fault == "dq_nan": dq[0] = np.nan
            if fault == "nan": q[0] = np.nan
            with self.assertRaises(RuntimeError) as raised:
                m.tick(q, dq, fault != "enable", fault != "mode", 3)
            self.assertIn("error_rad=", str(raised.exception))
            self.assertIn("dq_rad_s=", str(raised.exception))
            if fault == "enable": self.assertIn("enabled=False", str(raised.exception))
            if fault == "mode": self.assertIn("can_j=False", str(raised.exception))
            self.assertFalse(m.ready)

    def test_isolated_spikes_preserve_hold(self):
        m = Monitor(np.zeros(6))
        m.tick(np.zeros(6), np.zeros(6), True, True, 0)
        for i in range(1, 501):
            dq = np.zeros(6)
            if i in (219, 426): dq[4] = -.134
            for j, v in enumerate(dq): m.observe_velocity(j, i*.02, v)
            ready = m.tick(np.zeros(6), dq, True, True, i*.02)
            if i >= 100: self.assertTrue(ready)
        self.assertEqual(m.velocity_spike_samples, 2)

    def test_hold_records_speed_without_tripping_on_magnitude(self):
        for amplitude, oscillating in ((.06, False), (.06, True), (.5, False), (1., True)):
            m = Monitor(np.zeros(6))
            q, dq = np.zeros(6), np.zeros(6)
            m.tick(q, dq, True, True, 0.)
            self.assertTrue(m.tick(q, dq, True, True, 2.))
            for i in range(31):
                dq[3] = -amplitude if oscillating and i % 2 else amplitude
                t = 2. + i*.01
                self.assertTrue(m.observe_velocity(3, t, dq[3]))
                self.assertTrue(m.tick(q, dq, True, True, t))
            self.assertAlmostEqual(m.velocity.mean_abs[3], amplitude)

    def test_duplicates_and_stale(self):
        g = VelocityGuard()
        self.assertTrue(g.observe(0, 1., .1))
        for _ in range(100): self.assertFalse(g.observe(0, 1., .1))
        self.assertEqual(g.spikes, 1)
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            g.observe(0, 1.151, 0.)
        with self.assertRaisesRegex(RuntimeError, "backwards"):
            g.observe(0, .9, 0.)

    def test_nonfinite_between_ticks(self):
        for v in (float('nan'), float('inf')):
            m = Monitor(np.zeros(6))
            with self.assertRaises(RuntimeError): m.observe_velocity(2, .001, v)

    def test_independent_channels_and_abs_not_signed(self):
        g = VelocityGuard()
        for i in range(101):
            for j in range(6):
                g.observe(j, i*.01, .08 if i%6 == j else 0.)
        self.assertTrue(all(x < .02 for x in g.mean_abs))

    def test_spike_restarts_initial_settling(self):
        m = Monitor(np.zeros(6))
        m.tick(np.zeros(6), np.zeros(6), True, True, 0)
        self.assertFalse(m.tick(np.zeros(6), np.full(6, .1), True, True, 1.9))
        self.assertFalse(m.tick(np.zeros(6), np.zeros(6), True, True, 2))
        self.assertFalse(m.tick(np.zeros(6), np.zeros(6), True, True, 3.9))
        self.assertTrue(m.tick(np.zeros(6), np.zeros(6), True, True, 4))

    def test_guard_stale_restart_and_not_ready(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"status.json"
            data = dict(schema="sfyg_arm_monitor_v1", session="a", monotonic_s=10,
                        state="HOLD", ready=True, motor_output=False,
                        enabled=True, can_j=True, policy_sha256="sha")
            p.write_text(json.dumps(data))
            guard = ArmGuard(p, "sha")
            guard.check(10.1)
            with self.assertRaises(RuntimeError): guard.check(10.3)
            for change in ({"session": "b"}, {"ready": False}, {"enabled": False},
                           {"can_j": False}, {"state": "FAULT"}, {"motor_output": True}):
                p.write_text(json.dumps(data | change))
                with self.assertRaises(RuntimeError): guard.check(10.1)

    def test_xyzw_and_inverse_joint_mapping(self):
        from shadow_sfyg_locomotion import Coordinates, LEG_NAMES
        from sfyg_lifecycle import sdk_packet
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"map.json"
            data = dict(sdk_names=LEG_NAMES[::-1], zero_rad=[.1]*10,
                        sign=[-1]*10, imu_to_base=np.eye(3).tolist(), quaternion_order="xyzw")
            p.write_text(json.dumps(data))
            c = Coordinates(p)
            q = np.linspace(-1, 1, 10)
            # +90 degree roll: world-down projected in body is -Y.
            converted = c.convert((0,0,q,np.zeros(10)),
                                  (0,0,[2**-.5,0,0,2**-.5],[1,2,3]))
            np.testing.assert_allclose(converted[3], [0,-1,0], atol=1e-7)
            packet = sdk_packet(dict(q=converted[0], kp=np.ones(10), kd=np.ones(10)), c)
            np.testing.assert_allclose(packet["q"], q)
            # Pitch distinguishes quaternion conventions even if yaw/level does not.
            g = c.convert((0,0,q,np.zeros(10)),
                          (0,0,[0,2**-.5,0,2**-.5],[0]*3))[3]
            np.testing.assert_allclose(g, [1,0,0], atol=1e-7)
