"""Single SFYG: apply BASE XYZ forces to the payload COM and replay at 50 Hz."""
import argparse
from datetime import datetime
import json
import os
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

    def probe_command(self, arm, dq, target, force, tick):
        # T1 privileged channels are Fx/40, Fy/40 and Mz/10 at the payload.
        # A force applied at its COM has zero free moment there, including for vertical pulls.
        history = self.arm_history(arm, dq, target, tick)
        wrench = history.new_tensor([[force[0]/40., force[1]/40., 0.]])
        return self.execute(torch.cat((history, wrench), dim=1), tick)


class PullWindow:
    """Pick the gripper, drag XY, and add Z with the wheel or a Shift-drag."""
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
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 2.9, 115, -18
        self.start = None
        self.vertical = False
        self.wheel_z = 0.
        self.pickable = {bridge.payload, *(bridge.model.body(n).id for n in
                         ("gripper_base_Link", "gripper1_Link", "gripper2_Link"))}
        bridge.model.geom("payload_box").rgba[:] = [.05, .85, .9, 1]
        glfw.set_mouse_button_callback(self.window, self.click)
        glfw.set_scroll_callback(self.window, self.scroll)

    def scroll(self, win, dx, dy):
        if self.start is not None:
            self.wheel_z = float(np.clip(self.wheel_z + dy, -8., 8.))

    def click(self, win, button, action, mods):
        g = self.g
        if button != g.MOUSE_BUTTON_LEFT:
            return
        self.start = None
        self.wheel_z = 0.
        if action == g.PRESS:
            x, y = g.get_cursor_pos(win)
            w, h = g.get_window_size(win)
            if min(w, h) <= 0:
                return
            outputs = [np.zeros(1, dtype=np.int32) for _ in range(3)]
            body = mujoco.mjv_select(self.b.model, self.b.data, self.opt, w/h, x/w, 1-y/h,
                                     self.scene, np.zeros(3), *outputs)
            if body in self.pickable:
                self.start = (x,y)
                self.vertical = bool(mods & g.MOD_SHIFT)

    def force(self):
        if self.start is None:
            return np.zeros(3)
        dx, dy = (np.array(self.g.get_cursor_pos(self.window))-self.start)/20.
        f = np.array([dx, 0., self.wheel_z-dy]) if self.vertical else np.array([dx,-dy,self.wheel_z])
        return f * (8./max(8.,np.linalg.norm(f)))

    def render(self, label, force, estimate_xy, velocity):
        g, b = self.g, self.b
        self.cam.lookat[:] = b.data.xpos[b.base] + [0, 0, .18]
        mujoco.mjv_updateScene(b.model, b.data, self.opt, None, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        rotation = b.data.xmat[b.base].reshape(3,3)
        point = b.data.xipos[b.payload]
        def arrow_at(origin, vector, color, width):
            if self.scene.ngeom >= self.scene.maxgeom or np.linalg.norm(vector) < .001:
                return
            arrow = self.scene.geoms[self.scene.ngeom]
            self.scene.ngeom += 1
            mujoco.mjv_initGeom(arrow, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), origin,
                                np.eye(3).ravel(), np.array(color, np.float32))
            mujoco.mjv_connector(arrow, mujoco.mjtGeom.mjGEOM_ARROW, width, origin, origin+rotation@vector)
        arrow_at(point,.07*force,[1,.35,.05,1],.018)
        arrow_at(point+[0,0,.035],.07*np.r_[estimate_xy,0.],[.15,.82,1,1],.012)
        arrow_at(b.data.xpos[b.base],1.5*velocity,[.25,1,.25,1],.018)
        for axis, color in zip(np.eye(3), ([1,0,0,1],[0,.8,0,1],[.15,.3,1,1])):
            arrow_at(b.data.xpos[b.base]+[0,0,.14],.14*axis,color,.008)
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


def direction_metrics(rows):
    groups = {}
    for r in rows:
        f = np.asarray(r["force_base_n"])
        active = np.flatnonzero(abs(f)>1e-6)
        label = "rest" if not len(active) else "mixed"
        if len(active) == 1:
            axis = active[0]
            label = ("+" if f[axis]>0 else "-")+"XYZ"[axis]
        groups.setdefault(label, []).append(r)
    result = {}
    for label, group in groups.items():
        def values(key):
            return np.array([r[key] for r in group])
        f = values("force_base_n")
        v = values("velocity_base_m_s")
        norm = np.linalg.norm(f,axis=1)
        moving = norm > 1e-6
        result[label] = dict(frames=len(group), mean_force_n=f.mean(0).tolist(),
            mean_cmd_vx_vy_wz=values("command").mean(0).tolist(),
            mean_vxyz_m_s=v.mean(0).tolist(), mean_wz_rad_s=values("yaw_rate").mean(),
            mean_speed_along_force_m_s=float(np.mean(np.sum(v[moving]*f[moving],axis=1)/norm[moving])) if moving.any() else None,
            estimator_mae_fx_fy_n=np.abs(values("estimated_xy_n")-f[:,:2]).mean(0).tolist())
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    bundles = ROOT / "logs/hardware_bundles"
    p.add_argument("--controller", choices=["student","teacher","both","planar_probe"], default="both")
    p.add_argument("--low", type=Path, default=bundles/"sfyg_robust5000")
    p.add_argument("--student", type=Path, default=bundles/"sfyg_student500/model_500.pt")
    p.add_argument("--calibration", type=Path, default=Path(__file__).with_name("sfyg_s1_mujoco_calibration.json"))
    p.add_argument("--teacher", type=Path, default=bundles/"sfyg_teacher5000/model_5000.pt")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--sweep", action="store_true", help="0/2/4/6/8 N staircase then release")
    source.add_argument("--axis-sweep", action="store_true", help="Probe +X,-X,+Y,-Y,+Z,-Z at 8 N with release between directions")
    source.add_argument("--replay", type=Path, help="force.json from an earlier trial")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--duration", type=float, default=30.)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.headless and not (args.sweep or args.axis_sweep or args.replay):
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
        if "force_base_n" in plan:
            forces = np.asarray(plan["force_base_n"], float)
        else:
            x = np.asarray(plan["fx_base_n"], float)
            forces = np.column_stack((x,np.zeros_like(x),np.zeros_like(x)))
        if (plan["dt"] != s.dt or forces.ndim != 2 or forces.shape[1]!=3 or not len(forces) or
                not np.isfinite(forces).all() or np.any(np.linalg.norm(forces,axis=1)>8.00001)):
            raise ValueError("Expected 50 Hz BASE force vectors of magnitude <=8 N")
        n = len(forces)
    elif n*s.dt < 10:
        p.error("Use at least 10 seconds for settling, pull, and release")
    elif args.sweep:
        forces = np.zeros((n,3))
        for tick,t in enumerate(np.arange(n)*s.dt):
            if s.settle <= t < n*s.dt-3:
                forces[tick,0] = 2.*min(4,1+int(4*(t-s.settle)/(n*s.dt-3-s.settle)))
    elif args.axis_sweep:
        if args.duration < 30:
            p.error("Use >=30 seconds for six directional trials")
        forces = np.zeros((n,3))
        for direction, ticks in enumerate(np.array_split(np.arange(round(s.settle/s.dt), n-round(3/s.dt)),6)):
            forces[ticks[:len(ticks)*2//3],direction//2] = 8*(-1)**direction
    out = args.output or ROOT/"logs/mujoco"/(datetime.now().strftime("sfyg_pull_%Y%m%d_%H%M%S_%f")+f"_{os.getpid()}")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out}", flush=True)
    b = SFYGBridge(cfg,s.payload_mass,cfg["friction_coefficient"],s.delay_steps,42)
    report = dict(dt=s.dt, seed=42, student_sha=observer.policy.sha, low_sha=cfg["checkpoint_sha256"],
                  teacher_checkpoint_sha=observer.policy.manifest["teacher_sha256"] if teacher else None,
                  calibration={k:cal[k] for k in ("q_bias_rad","gain","cap_n","zero_n")},
                  force_point="paint_payload_Link COM; BASE XYZ; no applied couple",
                  estimator_channels=["Fx_N","Fy_N","Mz_Nm"], fz_estimated=False,
                  trained_force_domain="forward only", controllers={})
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
                    force = np.asarray(forces[tick] if forces is not None else
                        win.force() if s.settle <= t < n*s.dt-3 else np.zeros(3),np.float32)
                    fx = float(force[0])
                    q, dq = b.data.qpos[b.qpos[10:16]], b.data.qvel[b.qvel[10:16]]
                    branches = observer.infer(tick,q,dq)
                    native, corrected = branches["native"], branches["mujoco_cal"]
                    cmd = np.array([corrected["cmd_vx"],0,0],np.float32)
                    raw = corrected["raw_vx"]
                    if name == "teacher":
                        cmd = teacher.probe_command(q-b.defaults[10:16],dq,b.target[10:16]-b.defaults[10:16],force,tick)
                        raw = float(teacher.raw[0])
                    elif name == "planar_probe":
                        cmd = np.array([force[0]/40,force[1]/40,0],np.float32)
                        raw = None
                    step_frozen_low(b,low,cmd,force)
                    v, angular, gravity = b.base_state()
                    estimate_xy = [corrected["estimated_fx_n"], corrected["estimated_fy_n"]]
                    row = dict(time_s=t, fx=fx, q_rad=q.tolist(), dq_rad_s=dq.tolist(),
                               force_base_n=force.tolist(), estimated_xy_n=estimate_xy,
                               estimated_mz_nm=corrected["estimated_mz_nm"], command=cmd.tolist(),
                               velocity_base_m_s=v.tolist(), yaw_rate=float(angular[2]),
                               payload_position_world_m=b.data.xipos[b.payload].tolist(),
                               native_fx=native["estimated_fx_n"],
                               preclip_fx=(corrected["fx_before_gain_n"]-observer.zero)*observer.gain,
                               actor_fx=corrected["estimated_fx_n"], raw_vx=raw, cmd_vx=float(cmd[0]),
                               vx=float(v[0]), reference_vx=fx/40)
                    rows.append(row)
                    applied.append(force.tolist())
                    stream.write(json.dumps(row,allow_nan=False)+"\n")
                    if win:
                        status = "Recorded / scripted force" if forces is not None else "Grab cyan load: drag XY | wheel Z | Shift-drag XZ"
                        win.render(f"{name}   {t:.1f}s   {status}\nOrange: force XYZ {force.round(1)} N"
                                   f"\nBlue: estimated XY {np.round(estimate_xy,2)} N   Fz unavailable"
                                   f"\nCommand vx/vy/wz {cmd.round(3)}   Green: measured XYZ {v.round(3)} m/s"
                                   f"   yaw {angular[2]:+.2f} rad/s", force, estimate_xy, v)
                        time.sleep(max(0.,s.dt-time.monotonic()+start))
                    fault = termination(b,float(np.degrees(np.arccos(np.clip(-gravity[2],-1,1)))),s.dt)
                    if fault:
                        reason = fault
                        break
            forward_rows = [r for r in rows if r["fx"]>=0 and r["force_base_n"][1:] == [0.,0.]]
            # Keep historical longitudinal scores for fully longitudinal trials only.
            report["controllers"][name] = dict(reason=reason, frames=len(rows),
                metrics=metrics(rows) if len(forward_rows)==len(rows) else {},
                directions=direction_metrics(rows))
            print(name, reason, flush=True)
            for direction, stats in report["controllers"][name]["directions"].items():
                print(f"  {direction:5} n={stats['frames']}  cmd(vx,vy,wz)={np.round(stats['mean_cmd_vx_vy_wz'],3)}"
                      f"  velocity(x,y,z)={np.round(stats['mean_vxyz_m_s'],3)} m/s", flush=True)
            if name == controllers[0]:
                write_json(out/"force.json",dict(dt=s.dt,force_base_n=applied))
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
