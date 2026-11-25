"""Record final SDK-order RobotCmd messages for the SFYG no-output dry-run."""
import json
import time

import numpy as np

from shadow_sfyg_locomotion import vec


class RobotCmdLog:
    def __init__(self, stream, coords, effort):
        self.stream = stream
        self.names = list(coords.config["sdk_names"])
        self.limits = np.empty(10)
        self.limits[coords.order] = effort
        self.peak = np.zeros(10)
        self.over_count = np.zeros(10, dtype=int)
        self.count = self.evaluated = 0
        self.first_at = None
        self.last_at = None
        self.latest = None
        self.last_display = float("-inf")

    def record(self, msg, sample, state, fault, joy_at):
        """Called by the sole publisher thread, at the final dispatch boundary."""
        now = time.monotonic()
        cmd = {key: list(getattr(msg, key)) for key in
               ("mode", "motor_names", "parallel_solve_required", "q", "dq", "tau", "Kp", "Kd")}
        cmd["stamp"] = int(msg.stamp)
        row = dict(index=self.count + 1, monotonic_s=now, state=state, fault=fault,
                   motor_output=False, robot_cmd=cmd, joint_stamp=None, state_age_ms=None,
                   remote_age_s=None if joy_at is None else now - joy_at,
                   q_now=None, dq_now=None, tau_est_nm=None, effort_limit_nm=self.limits.tolist(), over_limit=None,
                   feedback_status="no_fresh_joint_imu_pair")
        tau = None
        if sample is not None:
            _, joint, _ = sample
            row.update(joint_stamp=joint[0], state_age_ms=(now - joint[1]) * 1000)
            try:
                q, dq = vec(joint[2], 10), vec(joint[3], 10)
                tau = vec(msg.Kp * (msg.q - q) + msg.Kd * (msg.dq - dq) + msg.tau, 10)
            except ValueError as exc:
                row["feedback_status"] = f"invalid estimate: {exc}"
            else:
                over = np.abs(tau) > self.limits
                row.update(feedback_status="ok", q_now=q.tolist(), dq_now=dq.tolist(),
                           tau_est_nm=tau.tolist(), over_limit=over.tolist())

        self.stream.write(json.dumps(row, allow_nan=False) + "\n")
        if tau is not None:
            self.evaluated += 1
            self.peak = np.maximum(self.peak, np.abs(tau))
            self.over_count += over
        if self.first_at is None:
            self.first_at = now
        self.last_at = now
        self.count += 1
        self.latest = row

    def rate(self):
        if self.count < 2 or self.last_at <= self.first_at:
            return 0.
        return (self.count - 1) / (self.last_at - self.first_at)

    def display(self, now):
        # Print on the terminal/control thread, not in the 200 Hz publishing thread.
        row = self.latest
        if row is None or now - self.last_display < .5:
            return
        self.last_display = now
        age = row["state_age_ms"]
        age_text = "unknown" if age is None else f"{age:.1f} ms"
        lines = [f"[DRY-RUN] intercepted={row['index']}  {self.rate():.1f} Hz  "
                 f"{row['state']}  state age {age_text}"]
        if row["tau_est_nm"] is None:
            lines.append(row["feedback_status"])
        else:
            cmd = row["robot_cmd"]
            lines.append("SDK joint                  q_des   q_now  dq_des  dq_now     Kp     Kd  tau_est  limit")
            for i, name in enumerate(self.names):
                flag = " OVER" if row["over_limit"][i] else ""
                lines.append(f"{i:2} {name:<21} {cmd['q'][i]:7.3f} {row['q_now'][i]:7.3f} "
                             f"{cmd['dq'][i]:7.3f} {row['dq_now'][i]:7.3f} "
                             f"{cmd['Kp'][i]:6.2f} {cmd['Kd'][i]:6.2f} "
                             f"{row['tau_est_nm'][i]:8.2f} {self.limits[i]:6.1f}{flag}")
        print("\n".join(lines), flush=True)

    def summary(self):
        return dict(intercept_count=self.count, evaluated_count=self.evaluated,
                    unavailable_estimate_count=self.count - self.evaluated,
                    intercept_rate_hz=self.rate(), sdk_joint_names=self.names,
                    effort_limit_nm=self.limits.tolist(),
                    peak_abs_tau_est_nm=self.peak.tolist() if self.evaluated else None,
                    over_limit_count=self.over_count.tolist())
