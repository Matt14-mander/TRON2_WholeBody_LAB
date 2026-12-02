"""Measure force-conditioned command distributions and replay commands on frozen SFYG."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diagnose_sfyg_student import foot_contacts
from run_sfyg_teacher import ROOT, SFYGBridge, load_bundle, step_frozen_low, termination, write_json


def simulate(b, low, commands, forces):
    b.reset()
    feet = [b.model.body(f"ankle_pitch_{side}_Link").id for side in ("L", "R")]
    previous = np.array(foot_contacts(b, feet))
    vx, releases = [], []
    for cmd, force in zip(commands, forces):
        step_frozen_low(b, low, cmd, force)
        v, _, gravity = b.base_state()
        contacts = np.array(foot_contacts(b, feet))
        vx.append(float(v[0]))
        releases.append(previous & ~contacts)
        previous = contacts
        reason = termination(b, np.degrees(np.arccos(np.clip(-gravity[2], -1, 1))), .02)
        if reason:
            raise RuntimeError(f"Trial terminated at {b.data.time:.2f}s: {reason}")
    return np.array(vx), np.array(releases)


def bin_label(f):
    magnitude = np.linalg.norm(f)
    if magnitude == 0:
        return "rest"
    axis = np.argmax(abs(f))
    direction = ("+" if f[axis] > 0 else "-") + "XYZ"[axis]
    if np.count_nonzero(abs(f) > 1e-6) > 1:
        direction = "mixed"
    upper = 2 * max(1, int(np.ceil((magnitude-1e-6)/2)))
    return f"{direction} ({upper-2},{upper}]N"


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=Path, required=True, help="teacher.jsonl or student.jsonl from endpoint pull")
    p.add_argument("--low", type=Path, default=ROOT/"logs/hardware_bundles/sfyg_robust5000")
    p.add_argument("--speeds", type=float, nargs="+", default=[0,.02,.05,.08,.09,.10,.125,.15,.2])
    p.add_argument("--loads", type=float, nargs="+", default=[0,4,6,8])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.steps.read_text().splitlines() if line.strip()]
    cfg, low = load_bundle(args.low)
    meta = json.loads((args.steps.parent/"summary.json").read_text())
    if meta["low_sha"] != cfg["checkpoint_sha256"] or meta["dt"] != .02:
        raise ValueError("Trace requires a matching frozen policy and 50 Hz timing")
    if not rows or not np.allclose([r["time_s"] for r in rows], np.arange(len(rows))*.02, atol=1e-6, rtol=0):
        raise ValueError("Expected consecutive 50 Hz rows starting at tick zero")
    cmds = np.array([r.get("command", [r["cmd_vx"],0,0]) for r in rows], np.float32)
    forces = np.array([r.get("force_base_n", [r["fx"],0,0]) for r in rows], np.float32)
    if not np.isfinite(cmds).all() or not np.isfinite(forces).all():
        raise ValueError("Nonfinite recording")
    if not all(np.isfinite(args.speeds)) or max(map(abs,args.speeds))>.3 or not all(np.isfinite(args.loads)) or max(map(abs,args.loads))>8:
        p.error("Use speeds within +/-0.3 m/s and loads within +/-8 N")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    b = SFYGBridge(cfg,.5,cfg["friction_coefficient"],2,meta["seed"])
    measured = np.array([r["vx"] for r in rows])
    groups = np.array([bin_label(f) for f in forces])
    result = dict(source=str(args.steps), low_sha=meta["low_sha"], dt=.02, bins={}, direct=[])
    for condition, f in (("same_load",forces), ("no_load",np.zeros_like(forces))):
        v, release = simulate(b,low,cmds,f)
        if condition == "same_load":
            result["max_replay_vx_error"] = float(abs(v-measured).max())
        for label in dict.fromkeys(groups):
            mask = groups == label
            c = cmds[mask,0]
            entry = result["bins"].setdefault(label, dict(frames=int(mask.sum()),
                cmd_mean=float(c.mean()), cmd_p10_p50_p90=np.quantile(c,[.1,.5,.9]).tolist(),
                cmd_zero_fraction=float(np.mean(c==0)), cmd_ge_010_fraction=float(np.mean(c>=.1)),
                logged_mean_vx=float(measured[mask].mean())))
            entry[condition] = dict(vx=float(v[mask].mean()), releases=release[mask].sum(0).tolist())
    print("Same-command/same-load max vx replay difference:",result["max_replay_vx_error"], flush=True)
    for label, row in result["bins"].items():
        print(label, json.dumps(row), flush=True)
    # Each trial starts from an independent reset; rest 3 s, hold 8 s, release 3 s.
    for load in args.loads:
        for speed in args.speeds:
            u = np.zeros((700,3),np.float32)
            f = np.zeros_like(u)
            u[150:550,0], f[150:550,0] = speed, load
            v, release = simulate(b,low,u,f)
            r = dict(load_n=load, cmd_vx=speed, mean_vx=float(v[150:550].mean()),
                     last2s_vx=float(v[450:550].mean()), releases=release[150:550].sum(0).tolist(),
                     release_tail_vx_rms=float(np.sqrt(np.mean(v[-100:]**2))))
            result["direct"].append(r)
            print("direct", json.dumps(r), flush=True)
    write_json(args.output/"summary.json",result)


if __name__ == "__main__":
    main()
