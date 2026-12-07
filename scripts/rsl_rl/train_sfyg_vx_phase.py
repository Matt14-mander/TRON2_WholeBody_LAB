"""Train only the longitudinal velocity row using recorded fit_0N closed-loop episodes."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from eval_sfyg_vx_three import PARENT, PARENT_SHA, ROW
from refit_sfyg_vx_history import features, reconstruct


def targets(rows, report, gain):
    ref = np.array([r["reference"][0] for r in rows])
    raw = np.array([r["native_raw_vx"] for r in rows])
    cmd = np.array([r["command"][0] for r in rows])
    vx = np.array([r["velocity"][0] for r in rows])
    t = np.array([r["time_s"] for r in rows])
    active = t > 3.01
    zero = np.abs(ref) < 1e-7
    fx = report["case"][0]
    if fx == 0:
        return {"idle": (active, np.zeros_like(ref))}
    if not report["start_confirmed"]:
        raise ValueError("Expected confirmed fit_0N start")
    confirmed = 3 + report["start_latency_s"]
    # Anchor the actual rising-force trajectory, including the first confirmed step.
    start = active & ~zero & (t <= confirmed + .02)
    hold = active & ~zero & ~start & (t < 13)
    ramp = (t >= 13) & ~zero
    sign = "forward" if fx > 0 else "backward"
    groups = {sign + "_start": (start, raw),
              sign + "_release_zero": (active & zero & (t >= 15), np.zeros_like(ref))}
    if fx < 0:
        # Correct a steady command from a full plateau average, avoiding gait-phase noise.
        plateau = hold & (t >= 5.02)
        if not plateau.any():
            raise ValueError("Missing backward plateau")
        maintain = np.clip(cmd[plateau].mean() + gain * (fx/40 - vx[plateau].mean()), -.30, 0.)
        steady = maintain * (ref / (fx/40))
        groups["backward_walk"] = (hold, steady)
        groups["backward_release_ramp"] = (ramp, steady)
    else:
        groups["forward_walk"] = (hold, raw)
        groups["forward_release_ramp"] = (ramp, ref)
    return groups


@torch.no_grad()
def train(args):
    sys.path.insert(0, str(Path("rsl_rl").resolve()))
    from rsl_rl.modules import ActorCritic

    folder = args.run / "fit_0N"
    manifest = json.loads((args.run / "inputs.json").read_text())
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if manifest.get(str(PARENT.as_posix())) != PARENT_SHA or digest(PARENT) != PARENT_SHA:
        raise ValueError("Parent differs from recorded run")
    if manifest.get(ROW.as_posix()) != digest(ROW):
        raise ValueError("fit_0N row differs from recorded run")
    parent = torch.load(PARENT, map_location="cpu", weights_only=False)
    old = torch.load(ROW, map_location="cpu", weights_only=True)
    actor = ActorCritic(147, 177, 9, actor_hidden_dims=[128]*3, critic_hidden_dims=[128]*3,
                        activation="elu").eval().requires_grad_(False)
    actor.load_state_dict(parent["model_state_dict"])
    theta = torch.cat((old["vx_weight"], old["vx_bias"].reshape(1))).double()
    report = json.loads((folder / "evaluation.json").read_text())
    def key(r):
        return r["case"][0], r["episode"], r["environment"]
    trials = {key(r): r for r in report["reports"]}
    expected = {(f,e,i) for f in (0,8,-8) for e in range(3) for i in range(4)}
    if not report["frozen_weights_verified"] or set(trials) != expected:
        raise ValueError("Incomplete fit_0N report")
    trajectories = defaultdict(list)
    with (folder / "steps.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            trajectories[key(r)].append(r)
    if set(trajectories) != expected:
        raise ValueError("Missing recorded trajectories")
    samples = defaultdict(list)
    for k, rows in trajectories.items():
        if not trials[k]["completed"] or len(rows) != 1000:
            raise ValueError(f"Incomplete episode {k}")
        # Reserve episode 2 (seed 144) for comparison after training.
        if k[1] == 2:
            continue
        x = features(actor.actor[:-1], reconstruct(rows), np.array([r["reference"] for r in rows]))
        native = torch.tensor([r["native_raw_vx"] for r in rows], dtype=x.dtype)
        torch.testing.assert_close(x @ theta, native, atol=1e-5, rtol=1e-5)
        for name, (mask, labels) in targets(rows, trials[k], args.gain).items():
            if not mask.any():
                raise ValueError(f"Empty {name} in {k}")
            samples[name].append((x[mask], torch.as_tensor(labels[mask], dtype=x.dtype)))
    # Each phase contributes equally regardless of duration. Fit a delta around fit_0N.
    gram = torch.eye(theta.numel(), dtype=theta.dtype) * args.ridge
    rhs = torch.zeros_like(theta)
    counts = {}
    for name, tracks in samples.items():
        counts[name] = sum(len(y) for _, y in tracks)
        for x, y in tracks:
            weight = (2 if name.endswith("_start") else 1) / (len(tracks)*len(y))
            gram.addmm_(x.T, x, alpha=weight)
            rhs += weight * (x.T @ (y - x @ theta))
    result = (theta + torch.linalg.solve(gram, rhs)).float()
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite velocity row")
    actor.actor[-1].weight[0].copy_(result[:-1])
    actor.actor[-1].bias[0].copy_(result[-1])
    metadata = dict(method="phase_conditioned_vx_targets", source=str(args.run),
                    parent_sha256=PARENT_SHA, initial_row_sha256=digest(ROW),
                    train_seeds=[142,143], gain=args.gain, ridge=args.ridge, phase_frames=counts)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(dict(model_state_dict=actor.state_dict(), sfyg_active_contract=parent["sfyg_active_contract"],
                    development_only=False, vx_training=metadata), args.out / "teacher_vx.pt")
    (args.out / "training.json").write_text(json.dumps(metadata, indent=2))
    print("Saved", args.out / "teacher_vx.pt", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gain", type=float, default=.5)
    parser.add_argument("--ridge", type=float, default=1e-5)
    args = parser.parse_args()
    if not (0 < args.gain <= 1 and np.isfinite(args.ridge) and args.ridge > 0):
        parser.error("Expected 0 < gain <= 1 and positive finite ridge")
    torch.set_num_threads(4)
    train(args)
