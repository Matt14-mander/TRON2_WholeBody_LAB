"""Offline supervised vy/wz head fit from longitudinal parent and recorded omni rollouts."""
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path

import numpy as np
import torch

from train_sfyg_active_teacher import compatible_active_weights
from refit_sfyg_vx_history import reconstruct, features
from sfyg_active_arm_core import ActiveSettings, contract, ROBUST_CHECKPOINT_SHA
from sfyg_handle_task import LATERAL_CASES, side_case
from rsl_rl.modules import ActorCritic


def load_actor(saved):
    actor = ActorCritic(147, 177, 9, actor_hidden_dims=[128]*3, critic_hidden_dims=[128]*3,
                        activation="elu").requires_grad_(False).eval()
    actor.load_state_dict(saved["model_state_dict"], strict=True)
    return actor.actor


@torch.no_grad()
def fit(parent_path, folder, out):
    run = json.loads((folder/"run.json").read_text())
    evaluation = json.loads((folder/"evaluation.json").read_text())
    args, omni = run["arguments"], run["contract"]
    if (not evaluation["frozen_weights_verified"] or evaluation["contract"] != omni
            or evaluation["mode"] != "eval" or not args["handle_omni"] or args["seed"] != 142
            or omni["low_policy_sha256"] != ROBUST_CHECKPOINT_SHA):
        raise ValueError("Expected seed-142 calibrated omni teacher evaluation")
    previous_path = Path(args["teacher_checkpoint"])
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)
    previous, parent = load(previous_path), load(parent_path)
    if not compatible_active_weights(previous, omni) or omni.get("probe_lateral_body_target_m_s") != .2:
        raise ValueError("Unexpected source evaluation checkpoint")
    s = ActiveSettings(**dict(omni["settings"], profile="longitudinal"))
    expected_parent = contract(ROBUST_CHECKPOINT_SHA, s)
    parent_spec = parent["sfyg_active_contract"]
    if (parent.get("development_only") or any(parent_spec.get(k) != v for k,v in expected_parent.items())
            or parent_spec.get("environment_settings") != dict(omni["environment_settings"], force_bounds=s.force_bounds)):
        raise ValueError("Expected matching longitudinal production parent")

    original = load_actor(parent)
    replay = load_actor(previous)
    cases = [(fx,0.,0.) for fx in (0.,8.,-8.)] + [tuple(side_case(*c)) for c in LATERAL_CASES]
    expected = {(c,e,i) for c in cases for e in range(3) for i in range(4)}
    if {(tuple(r["case"]),r["episode"],r["environment"]) for r in evaluation["reports"]
            if r["completed"]} != expected:
        raise ValueError("Incomplete evaluation")
    batches = []
    gram = torch.zeros(129,129,dtype=torch.double)
    rhs = torch.zeros(129,2,dtype=torch.double)
    with (folder/"steps.jsonl").open() as stream:
        records = (json.loads(line) for line in stream)
        for (case, ep), group in groupby(records, lambda r:(tuple(r["case"]),r["episode"])):
            episodes = defaultdict(list)
            for row in group:
                episodes[row["environment"]].append(row)
            for env, rows in episodes.items():
                expected.remove((case,ep,env))
                if len(rows) != 1000:
                    raise ValueError("Unexpected episode length")
                h = reconstruct(rows)
                ref = np.asarray([r["reference"] for r in rows], dtype=np.float32)
                obs = torch.from_numpy(np.column_stack((h,ref)))
                torch.testing.assert_close(replay(obs), torch.tensor([r["raw_action"] for r in rows]),
                                           atol=3e-5, rtol=3e-5)
                x = features(original[:-1],h,ref)
                # Recorded base-frame references already include the force envelope.
                y = torch.from_numpy(ref[:,1:].copy()).double()
                y[:,0] *= 1.25
                if ep < 2:
                    gram.addmm_(x.T,x)
                    rhs.addmm_(x.T,y)
                else:
                    batches.append((case,x,y))
    if expected:
        raise ValueError("Missing training/evaluation trajectories")
    gram /= 56000
    rhs /= 56000
    ridge = 1e-7
    weights = torch.linalg.solve(gram + ridge*torch.eye(129,dtype=gram.dtype),rhs).float()
    if not torch.isfinite(weights).all():
        raise ValueError("Nonfinite fitted rows")
    # Clone only the last layer's tensors. All other checkpoint tensors are inherited verbatim.
    state = parent["model_state_dict"].copy()
    prefix = f"actor.{len(original)-1}."
    for name, values in (("weight",weights[:-1].T),("bias",weights[-1])):
        key = prefix+name
        state[key] = state[key].clone()
        state[key][1:3].copy_(values)
        assert torch.equal(state[key][[0,3,4,5,6,7,8]], parent["model_state_dict"][key][[0,3,4,5,6,7,8]])
    metadata = dict(parent=str(parent_path), trajectories=str(folder), train_seeds=[142,143],
                    held_out_seed=144, ridge=ridge, updated_rows=[1,2])
    for c in cases:
        errors = torch.cat([x.float()@weights-y for case,x,y in batches if case==c])
        print(f"seed 144 {c} raw command RMSE vy,wz:",errors.square().mean(0).sqrt().tolist())
    out.mkdir(parents=True,exist_ok=False)
    torch.save(dict(model_state_dict=state,sfyg_active_contract=omni,development_only=False,
                    head_training=metadata),out/"teacher_vy_wz.pt")
    print("Saved",out/"teacher_vy_wz.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent","eval","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    fit(args.parent,args.eval,args.out)
