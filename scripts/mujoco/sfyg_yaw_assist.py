"""One-shot aid for the single SFYG in-place -0.30 rad/s request."""
from collections import deque

import numpy as np


class YawStartAssist:
    def __init__(self, dt):
        self.frames = round(.5 / dt)
        self.history = deque(maxlen=self.frames)
        self.quiet = deque(maxlen=self.frames)
        self.state = "idle"

    def command(self, request):
        if not np.allclose(request, [0., 0., -.30], atol=1e-6, rtol=0):
            self.state = "idle"
            self.history.clear()
        elif self.state == "idle":
            at_rest = len(self.quiet) == self.frames and all(self.quiet)
            self.state = "boost" if at_rest else "pass"
        elif self.state == "boost" and len(self.history) == self.frames:
            if np.mean(self.history) < -.175:
                self.state = "pass"
        executed = request.copy()
        if self.state == "boost":
            executed[2] = -.35
        return executed

    def observe(self, request, velocity):
        self.quiet.append(bool(np.all(request == 0) and
                               np.all(np.abs(velocity) < [.05, .05, .10])))
        if self.state == "boost":
            self.history.append(float(velocity[2]))


def yaw_results(rows, initial_heading, dt, completed):
    """Use the same actual-speed onset criterion for both arms of the comparison."""
    wz = np.array([r["wz"] for r in rows])
    t = np.array([r["time_s"] for r in rows])
    heading = np.unwrap([initial_heading] + [r["heading_rad"] for r in rows])
    drive = np.flatnonzero([r["requested_wz"] < -.29 for r in rows])
    if not len(drive):
        return {"start_latency_s": None, "release_stable": None}
    first, last = drive[0], drive[-1]
    window = round(.5/dt)
    hits = []
    if len(drive) >= window:
        hits = np.flatnonzero(np.convolve(wz[drive], np.ones(window)/window, "valid") < -.15)
    tail = np.array([[r[k] for k in ("vx","vy","wz")] for r in rows if r["time_s"] > 18.+1e-7])
    stable = bool(completed and len(tail) == round(2/dt) and
                  np.all(np.sqrt(np.mean(tail**2, axis=0)) < [.05,.05,.10]))
    boost = [i for i in drive if rows[i]["assist_boost"]]
    handoff = t[boost[-1]] if boost and boost[-1] < last else None
    return dict(start_latency_s=float((hits[0]+window)*dt) if len(hits) else None,
                handoff_sim_s=handoff, boost_s=len(boost)*dt,
                turn_deg=float(np.rad2deg(heading[last+1]-heading[first])),
                release_drift_deg=float(np.rad2deg(heading[-1]-heading[last+1])) if last+1<len(rows) else None,
                release_stable=stable if completed else None)
