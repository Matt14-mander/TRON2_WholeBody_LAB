"""Single SFYG endpoint pull: record BASE Fx at 50 Hz, replay the identical input on T1/S1."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
import torch

from run_sfyg_teacher import ROOT, SFYGBridge, load_bundle, step_frozen_low, termination, write_json
from sfyg_teacher_policy import ArmHistoryPolicy, TeacherPolicy
from sfyg_teacher_core import check_teacher, runner_config
from sfyg_policy import sha256

sys.path.insert(0, str(ROOT / "scripts/hardware"))
from shadow_sfyg_student import Shadow


class PairedTeacher(TeacherPolicy):
    def __init__(self, checkpoint, student, low_config):
        from rsl_rl.modules import ActorCritic

        if sha256(checkpoint) != student.manifest["teacher_sha256"]:
            raise ValueError("T1 checkpoint differs from the teacher recorded in S1")
        contract = student.manifest["teacher_contract"]
        ArmHistoryPolicy.__init__(self, contract, low_config)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        check_teacher(saved, contract)
        model = ActorCritic(147, 177, 9, **runner_config()["policy"])
        model.load_state_dict(saved["model_state_dict"])
        self.actor = model.actor.eval().requires_grad_(False)


class PullWindow:
    """Pick the end load or gripper. Horizontal drag distance sets forward pull."""
    def __init__(self, bridge):
        import glfw
        self.g = glfw
        if not glfw.init():
            raise RuntimeError("GLFW display unavailable. Use --headless with a sweep or replay.")
        self.window = glfw.create_window(960, 720, "SFYG endpoint pull", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Could not create the MuJoCo window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(0)
        self.b = bridge
        self.ctx = mujoco.MjrContext(bridge.model, 100)
        self.scene = mujoco.MjvScene(bridge.model, maxgeom=2000)
        self.opt = mujoco.MjvOption()
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 2.7, 90, -12
        self.start = None
        self.pickable = {bridge.payload, *(bridge.model.body(n).id for n in
                         ("gripper_base_Link", "gripper1_Link", "gripper2_Link"))}
        bridge.model.geom("payload_box").rgba[:] = [.05, .85, .9, 1]
        glfw.set_mouse_button_callback(self.window, self.click)

    def click(self, win, button, action, mods):
        g = self.g
        if button != g.MOUSE_BUTTON_LEFT:
            return
        self.start = None
        if action == g.PRESS:
            x, y = g.get_cursor_pos(win)
            w, h = g.get_window_size(win)
            if min(w, h) <= 0:
                return
            outputs = [np.zeros(1, dtype=np.int32) for _ in range(3)]
            body = mujoco.mjv_select(self.b.model, self.b.data, self.opt, w/h, x/w, 1-y/h,
                                     self.scene, np.zeros(3), *outputs)
            if body in self.pickable:
                self.start = x

    def force(self):
        if self.start is None:
            return 0.
        return float(np.clip((self.g.get_cursor_pos(self.window)[0] - self.start) / 20., 0., 8.))

    def render(self, label, fx=0.):
        g, b = self.g, self.b
        self.cam.lookat[:] = b.data.xpos[b.base] + [0, 0, .18]
        mujoco.mjv_updateScene(b.model, b.data, self.opt, None, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        if fx > 0 and self.scene.ngeom < self.scene.maxgeom:
            arrow = self.scene.geoms[self.scene.ngeom]
            self.scene.ngeom += 1
            point = b.data.xipos[b.payload]
            tip = point + b.data.xmat[b.base].reshape(3,3)[:,0] * (.07 * fx)
            mujoco.mjv_initGeom(arrow, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), point,
                                np.eye(3).ravel(), np.array([1,.35,.05,1], np.float32))
            mujoco.mjv_connector(arrow, mujoco.mjtGeom.mjGEOM_ARROW, .015, point, tip)
        rect = mujoco.MjrRect(0, 0, *g.get_framebuffer_size(self.window))
        mujoco.mjr_render(rect, self.scene, self.ctx)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_SHADOW, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           rect, label, "", self.ctx)
        g.swap_buffers(self.window)
        g.poll_events()

    def close(self):
        self.ctx.free()
        self.g.destroy_window(self.window)
        self.g.terminate()


def metrics(rows):
    out = {}
    groups = [("all", rows), ("pull", [r for r in rows if r["fx"] > 0]),
                         ("rest", [r for r in rows if r["fx"] == 0]),
                         ("release_last_2s", rows[-100:] if len(rows) >= 100 and
                          all(r["fx"] == 0 for r in rows[-100:]) else [])]
    for upper in (2, 4, 6, 8):
        groups.append((f"fx_({upper-2},{upper}]N", [r for r in rows if upper-2 < r["fx"] <= upper]))
    for label, group in groups:
        if not group:
            continue
        def col(k):
            return np.array([r[k] for r in group])
        fx, ref = col("fx"), col("reference_vx")
        stats = dict(frames=len(group), mean_fx_n=fx.mean(), mean_cmd=col("cmd_vx").mean(),
                     mean_vx=col("vx").mean(), cmd_rmse=np.mean((col("cmd_vx")-ref)**2)**.5,
                     vx_rmse=np.mean((col("vx")-ref)**2)**.5)
        for key in ("native_fx", "preclip_fx", "actor_fx"):
            stats[key+"_mae_n"] = np.abs(col(key)-fx).mean()
            stats[key+"_bias_n"] = (col(key)-fx).mean()
        # Binary intent: a resolvable forward reference vs a command outside the 0.02 deadband.
        requested, commanded = ref > .02, col("cmd_vx") > .02
        stats["forward_idle_agreement"] = np.mean(requested == commanded)
        stats["missed_forward_frames"] = int(np.sum(requested & ~commanded))
        stats["false_forward_frames"] = int(np.sum(~requested & commanded))
        stats["mean_estimated_fx_n"] = col("actor_fx").mean()
        stats["upper_clip_fraction"] = np.mean(col("preclip_fx") > 8)
        out[label] = stats
    return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    bundles = ROOT / "logs/hardware_bundles"
    p.add_argument("--controller", choices=["student","teacher","both"], default="both")
    p.add_argument("--low", type=Path, default=bundles/"sfyg_robust5000")
    p.add_argument("--student", type=Path, default=bundles/"sfyg_student500/model_500.pt")
    p.add_argument("--calibration", type=Path, default=Path(__file__).with_name("sfyg_s1_mujoco_calibration.json"))
    p.add_argument("--teacher", type=Path, default=bundles/"sfyg_teacher5000/model_5000.pt")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--sweep", action="store_true", help="0/2/4/6/8 N staircase then release")
    source.add_argument("--replay", type=Path, help="force.json from an earlier trial")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--duration", type=float, default=30.)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.headless and not (args.sweep or args.replay):
        p.error("Mouse acquisition requires a window")
    torch.set_num_threads(1)
    cfg, low = load_bundle(args.low)
    cal = json.loads(args.calibration.read_text())
    observer = Shadow(args.student, cal)
    s = observer.policy.settings
    if cfg["checkpoint_sha256"] != cal["low_checkpoint_sha256"] or any(
        cfg.get(k) != v for k,v in observer.policy.manifest["teacher_contract"]["low_interface"].items()
    ):
        raise ValueError("Student and locomotion bundle mismatch")
    controllers = ["student", "teacher"] if args.controller == "both" else [args.controller]
    teacher = PairedTeacher(args.teacher, observer.policy, cfg) if "teacher" in controllers else None
    n = round(args.duration/s.dt)
    forces = None
    if args.replay:
        plan = json.loads(args.replay.read_text())
        forces = np.asarray(plan["fx_base_n"], float)
        if (plan["dt"] != s.dt or forces.ndim != 1 or not len(forces) or
                not np.isfinite(forces).all() or np.any((forces < 0) | (forces > 8))):
            raise ValueError("Invalid 50 Hz, 0..8 N endpoint pull recording")
        n = len(forces)
    elif n*s.dt < 10:
        p.error("Use at least 10 seconds for settling, pull, and release")
    elif args.sweep:
        forces = [0. if t < s.settle or t >= n*s.dt-3 else
                  2.*min(4, 1+int(4*(t-s.settle)/(n*s.dt-3-s.settle))) for t in np.arange(n)*s.dt]
    out = args.output or ROOT/"logs/mujoco"/datetime.now().strftime("sfyg_pull_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out}", flush=True)
    b = SFYGBridge(cfg,s.payload_mass,cfg["friction_coefficient"],s.delay_steps,42)
    report = dict(dt=s.dt, seed=42, student_sha=observer.policy.sha, low_sha=cfg["checkpoint_sha256"],
                  teacher_checkpoint_sha=observer.policy.manifest["teacher_sha256"] if teacher else None,
                  calibration={k:cal[k] for k in ("q_bias_rad","gain","cap_n","zero_n")},
                  force_point="paint_payload_Link COM; BASE +X", controllers={})
    win = None if args.headless else PullWindow(b)
    try:
        for name in controllers:
            b.reset()
            observer.history.reset(slice(None))
            if teacher:
                teacher.reset()
            rows, applied = [], []
            reason = "completed"
            if win:
                win.start = None
            with (out/(name+".jsonl")).open("x") as stream:
                for tick in range(n):
                    start = time.monotonic()
                    if win and win.g.window_should_close(win.window):
                        reason = "window_closed"
                        break
                    t = tick*s.dt
                    fx = float(forces[tick]) if forces is not None else (
                        win.force() if s.settle <= t < n*s.dt-3 else 0.)
                    force = np.array([fx,0,0],np.float32)
                    q, dq = b.data.qpos[b.qpos[10:16]], b.data.qvel[b.qvel[10:16]]
                    branches = observer.infer(tick,q,dq)
                    native, corrected = branches["native"], branches["mujoco_cal"]
                    cmd = np.array([corrected["cmd_vx"],0,0],np.float32)
                    raw = corrected["raw_vx"]
                    if name == "teacher":
                        cmd = teacher.command(q-b.defaults[10:16],dq,b.target[10:16]-b.defaults[10:16],force,tick)
                        raw = float(teacher.raw[0])
                    step_frozen_low(b,low,cmd,force)
                    v, _, gravity = b.base_state()
                    row = dict(time_s=t, fx=fx, q_rad=q.tolist(), dq_rad_s=dq.tolist(),
                               native_fx=native["estimated_fx_n"],
                               preclip_fx=(corrected["fx_before_gain_n"]-observer.zero)*observer.gain,
                               actor_fx=corrected["estimated_fx_n"], raw_vx=raw, cmd_vx=float(cmd[0]),
                               vx=float(v[0]), reference_vx=fx/40)
                    rows.append(row)
                    applied.append(fx)
                    stream.write(json.dumps(row,allow_nan=False)+"\n")
                    if win:
                        status = "REPLAY" if forces is not None else "Drag cyan load RIGHT; release for 0 N"
                        win.render(f"{name}  {status}\nt={t:.1f}  Fx={fx:.1f}  S1 est={row['actor_fx']:.2f} N"
                                   f"  cmd={cmd[0]:.3f}  vx={v[0]:.3f} m/s", fx)
                        time.sleep(max(0.,s.dt-time.monotonic()+start))
                    fault = termination(b,float(np.degrees(np.arccos(np.clip(-gravity[2],-1,1)))),s.dt)
                    if fault:
                        reason = fault
                        break
            report["controllers"][name] = dict(reason=reason, frames=len(rows), metrics=metrics(rows))
            print(name, reason, report["controllers"][name]["metrics"].get("pull"), flush=True)
            if name == controllers[0]:
                write_json(out/"force.json",dict(dt=s.dt,fx_base_n=applied))
                if forces is None:
                    forces = applied
            write_json(out/"summary.json",report)
            if reason != "completed":
                return 2
    finally:
        if win:
            win.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
