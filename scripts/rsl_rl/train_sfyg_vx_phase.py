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


def zero_refit_targets(rows, report):
    t = np.asarray([r["time_s"] for r in rows])
    ref = np.asarray([r["reference"][0] for r in rows])
    raw = np.asarray([r["raw_action"][0] for r in rows])
    zero = np.abs(ref) < 1e-7
    active = t > 3.01
    zeros = np.zeros_like(raw)
    if report["case"][0] == 0:
        filtered = 0.
        streak = 0
        window = np.zeros_like(active)
        for i, r in enumerate(rows):
            filtered += .2 * (r["velocity"][0] - filtered)
            streak = streak + 1 if 3 <= t[i] < 13 and abs(filtered) >= .05 else 0
            if streak == 10:
                # Include the lead-up to onset and 0.5 s after confirmation.
                window = active & (t >= t[i-9] - .5) & (t <= t[i] + .5)
                break
        if bool(window.any()) != bool(report["zero_force_motion"]):
            raise ValueError("Reconstructed idle event disagrees with evaluation")
        groups = {"idle_background": (active & ~window, zeros)}
        if window.any():
            groups["idle_event"] = (window, zeros)
        return groups

    if not report["start_confirmed"]:
        raise ValueError("Expected a successful teacher_vx start")
    side = "forward" if report["case"][0] > 0 else "backward"
    confirm = 3 + report["start_latency_s"]
    loaded = ~zero
    return {
        side + "_start": (loaded & (t <= confirm + .02), raw),
        side + "_walk": (loaded & (t > confirm + .02) & (t < 13), raw),
        side + "_ramp": (loaded & (t >= 13), raw),
        side + "_release": (zero & (t >= 15) & (t < 18), zeros),
        side + "_tail": (zero & (t >= 18), zeros),
    }


def constrained_row(gram, rhs, anchors, limit):
    """Solve the ridge QP with two-sided bounds on each recorded anchor."""
    from scipy.optimize import LinearConstraint, minimize

    # With gram = L L.T and z = L.T delta, the objective is a Euclidean projection.
    lower = torch.linalg.cholesky(gram)
    center = torch.linalg.solve_triangular(lower, rhs[:, None], upper=False).flatten().numpy()
    a = torch.linalg.solve_triangular(lower, anchors.T, upper=False).T.contiguous().numpy()
    # Leave room for solver tolerances and conversion to the stored float32 row.
    bound = limit * .999
    selected = np.zeros(len(a), dtype=bool)
    z = center.copy()
    for iteration in range(200):
        violation = np.abs(a @ z) - bound
        if violation.max() <= min(1e-9, limit * 1e-6):
            delta = torch.linalg.solve_triangular(lower.T, torch.from_numpy(z)[:, None], upper=True)
            return delta.flatten(), iteration, int(selected.sum())
        candidates = np.flatnonzero((violation > 0) & ~selected)
        if not candidates.size:
            raise RuntimeError("QP solver did not satisfy its active constraints")
        selected[candidates[np.argsort(violation[candidates])[-16:]]] = True
        constraint = LinearConstraint(a[selected], -bound, bound)
        sol = minimize(lambda p: .5 * np.sum((p-center)**2), z, jac=lambda p: p-center,
                       constraints=[constraint], method="SLSQP",
                       options={"ftol": 1e-12, "maxiter": 500})
        if not sol.success or not np.isfinite(sol.x).all():
            raise RuntimeError(f"Velocity QP failed: {sol.message}")
        z = sol.x
    raise RuntimeError("Velocity QP exceeded constraint-generation iteration budget")


@torch.no_grad()
def train(args):
    sys.path.insert(0, str(Path("rsl_rl").resolve()))
    from rsl_rl.modules import ActorCritic

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    refit = args.parent is not None
    if refit:
        folder = args.run / "new"
        cfg = json.loads((folder / "run.json").read_text())
        parent_sha = digest(args.parent)
        if cfg["experiment"]["checkpoint_sha256"] != parent_sha or cfg["arguments"]["seed"] != 142:
            raise ValueError("Evaluation seed or teacher checkpoint mismatch")
        parent = torch.load(args.parent, map_location="cpu", weights_only=False)
    else:
        folder = args.run / "fit_0N"
        manifest = json.loads((args.run / "inputs.json").read_text())
        if manifest.get(PARENT.as_posix()) != PARENT_SHA or digest(PARENT) != PARENT_SHA:
            raise ValueError("Parent differs from recorded run")
        if manifest.get(ROW.as_posix()) != digest(ROW):
            raise ValueError("fit_0N row differs from recorded run")
        parent = torch.load(PARENT, map_location="cpu", weights_only=False)
        old = torch.load(ROW, map_location="cpu", weights_only=True)
    actor = ActorCritic(147, 177, 9, actor_hidden_dims=[128]*3, critic_hidden_dims=[128]*3,
                        activation="elu").eval().requires_grad_(False)
    actor.load_state_dict(parent["model_state_dict"])
    head = actor.actor[-1]
    theta = (torch.cat((head.weight[0], head.bias[:1])) if refit else
             torch.cat((old["vx_weight"], old["vx_bias"].reshape(1)))).double()
    report = json.loads((folder / "evaluation.json").read_text())
    def key(r):
        return r["case"][0], r["episode"], r["environment"]
    trials = {key(r): r for r in report["reports"]}
    expected = {(f,e,i) for f in (0,8,-8) for e in range(3) for i in range(4)}
    if not report["frozen_weights_verified"] or set(trials) != expected:
        raise ValueError("Incomplete baseline report")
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
        native = torch.tensor([r["raw_action"][0] if refit else r["native_raw_vx"] for r in rows], dtype=x.dtype)
        torch.testing.assert_close(x @ theta, native, atol=1e-5, rtol=1e-5)
        phases = zero_refit_targets(rows, trials[k]) if refit else targets(rows, trials[k], args.gain)
        for name, (mask, labels) in phases.items():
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
            priority = 2 if name.endswith("_start") else 1
            if refit:
                priority = 4 if name == "idle_event" or name.endswith(("_release", "_tail")) else 1
            weight = priority / (len(tracks)*len(y))
            gram.addmm_(x.T, x, alpha=weight)
            rhs += weight * (x.T @ (y - x @ theta))
    delta = torch.linalg.solve(gram, rhs)
    if refit:
        anchors = {name: torch.cat([x for x, _ in tracks]) for name, tracks in samples.items()
                   if name.endswith(("_start", "_walk", "_ramp"))}
        all_x = torch.cat(list(anchors.values()))
        shift = (all_x @ delta).abs().max().item()
        delta, rounds, constraints = constrained_row(gram, rhs, all_x, args.max_anchor_shift)
    result = (theta + delta).float()
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite velocity row")
    actor.actor[-1].weight[0].copy_(result[:-1])
    actor.actor[-1].bias[0].copy_(result[-1])
    metadata = dict(source=str(args.run), train_seeds=[142,143], ridge=args.ridge, phase_frames=counts)
    if refit:
        metadata.update(method="constrained_idle_release_refit", parent_sha256=parent_sha,
                        max_anchor_shift=args.max_anchor_shift, unbounded_anchor_shift=shift,
                        solver_rounds=rounds, solver_constraint_rows=constraints)
        # Compare the actual float32 head outputs, as well as the analytical shifts.
        old_weight = head.weight.clone()
        old_bias = head.bias.clone()
        old_weight[0], old_bias[0] = theta[:-1].float(), theta[-1].float()
        stats = {}
        for name, x in anchors.items():
            h = x[:, :-1].float().contiguous()
            applied = (head(h)[:, 0] - torch.nn.functional.linear(h, old_weight, old_bias)[:, 0])
            exact = x @ (result.double() - theta)
            peak = max(applied.abs().max().item(), exact.abs().max().item())
            if not np.isfinite(peak) or peak > args.max_anchor_shift:
                raise RuntimeError(f"{name}: stored vx row violates anchor bound ({peak})")
            near = int((applied.abs() >= .99 * args.max_anchor_shift).sum())
            stats[name] = dict(near=near, frames=len(x), fraction=near/len(x), max_shift=peak)
        metadata["anchor_phases"] = stats
        print("Loaded phases by fraction within 1% of +/- bound:")
        for name, stat in sorted(stats.items(), key=lambda item: -item[1]["fraction"]):
            print(f"{name}: {stat['near']}/{stat['frames']} ({stat['fraction']:.2%}), "
                  f"max |change|={stat['max_shift']:.7f} m/s")
        for name, tracks in samples.items():
            before = torch.cat([x @ theta-y for x,y in tracks])
            after = torch.cat([x @ result.double()-y for x,y in tracks])
            print(f"{name}: target RMS error {before.square().mean().sqrt():.5f} -> "
                  f"{after.square().mean().sqrt():.5f} m/s")
    else:
        metadata.update(method="phase_conditioned_vx_targets", parent_sha256=PARENT_SHA,
                        initial_row_sha256=digest(ROW), gain=args.gain)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(dict(model_state_dict=actor.state_dict(), sfyg_active_contract=parent["sfyg_active_contract"],
                    development_only=False, vx_training=metadata), args.out / "teacher_vx.pt")
    (args.out / "training.json").write_text(json.dumps(metadata, indent=2))
    print("Saved", args.out / "teacher_vx.pt", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--parent", type=Path, help="Refit this evaluated teacher_vx using --run/new")
    parser.add_argument("--max-anchor-shift", type=float, default=.01,
                        help="Maximum raw vx change on recorded loaded training frames (m/s)")
    parser.add_argument("--gain", type=float, default=.5)
    parser.add_argument("--ridge", type=float, default=1e-5)
    args = parser.parse_args()
    if not np.isfinite(args.max_anchor_shift) or args.max_anchor_shift <= 0:
        parser.error("Expected a positive finite anchor shift")
    if not (0 < args.gain <= 1 and np.isfinite(args.ridge) and args.ridge > 0):
        parser.error("Expected 0 < gain <= 1 and positive finite ridge")
    torch.set_num_threads(4)
    train(args)
