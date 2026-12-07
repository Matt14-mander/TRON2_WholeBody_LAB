"""Fine-tune the history-only vx student on its own zero-force transients."""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from refit_sfyg_vx_history import reconstruct
from train_sfyg_active_student_vx import ActiveVxStudent, evaluate, read_shards


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_jump(t, cmd, threshold):
    diff = np.diff(cmd, prepend=0.)
    hits = np.flatnonzero((t > 3.01) & (t < 13.) &
                          (np.abs(diff) >= threshold) & (np.abs(cmd) >= threshold))
    return int(hits[0]) if hits.size else None


@torch.no_grad()
def windows(root, model, threshold):
    cfg = json.loads((root/"student/run.json").read_text())["arguments"]
    assert (cfg["seed"], cfg["num_envs"], cfg["episodes"]) == (142, 4, 3)
    report = json.loads((root/"student/evaluation.json").read_text())
    trials = defaultdict(list)
    def key(r):
        return cfg["seed"] + r["episode"], r["environment"], r["case"][0]
    stats = {key(r): r for r in report["reports"]}
    expected = {(s,e,f) for s in (142,143,144) for e in range(4) for f in (0,8,-8)}
    if set(stats) != expected or not report["frozen_weights_verified"]:
        raise ValueError("Unexpected closed-loop cases or low policy")
    with (root/"student/steps.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            trials[key(r)].append(r)
    if set(trials) != expected:
        raise ValueError("Incomplete rollout file")
    pools, events = defaultdict(list), []
    for seed in (142,143,144):
        for env in range(4):
            for fx in (0,8,-8):
                k = seed,env,fx
                rows = trials.pop(k)
                t = np.array([r["time_s"] for r in rows])
                if not stats[k]["completed"] or len(t)!=1000 or not np.allclose(np.diff(t),.02,atol=3e-6):
                    raise ValueError(f"Invalid rollout {k}")
                cmd = np.array([r["command"][0] for r in rows])
                hist = torch.from_numpy(reconstruct(rows))
                raw = torch.tensor([r["student_raw_vx"] for r in rows],dtype=hist.dtype)
                torch.testing.assert_close(model(hist).flatten(), raw, atol=1e-5, rtol=1e-5)
                if fx == 0:
                    if any(r["applied_wrench"][0] != 0 for r in rows):
                        raise ValueError("Expected a zero-force trajectory")
                    jump = first_jump(t,cmd,threshold)
                    events.append(dict(seed=seed,env=env,jump_step=jump,
                                       jump_end_s=float(t[jump]) if jump is not None else None))
                    if jump is None:
                        continue
                    # Include one preceding input and the next eight steps (3.22-3.40 for step 161).
                    indices = np.arange(len(rows))
                    mask = (indices >= jump-1) & (indices <= jump+8)
                    label = torch.zeros(len(rows),1)
                else:
                    # Preserve genuine starts, even if the matched idle episode has no jump.
                    # Add the event-aligned interval when it falls in the force rise.
                    end = 3 + (stats[k]["start_latency_s"] if stats[k]["start_confirmed"] else 2.)
                    mask = (t > 3.01) & (t <= min(13.,end+.16))
                    if jump is not None:
                        indices = np.arange(len(rows))
                        mask |= (indices >= jump-1) & (indices <= jump+8) & (t < 5.)
                    # Counterfactual teacher execution on these same student-visited states.
                    ref = torch.tensor([r["reference"][0] for r in rows])
                    label = torch.tensor([r["teacher_raw_vx_on_student_history"] for r in rows])
                    label = label.clamp(-.3,.3).masked_fill(ref == 0,0.)[:,None]
                pools[seed,fx].append((hist[mask],label[mask]))
    return pools, events


def joined(tracks):
    return torch.cat([h for h,_ in tracks]), torch.cat([y for _,y in tracks])


def run(a):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    shards, manifest = read_shards(a.data)
    saved = torch.load(a.parent,map_location="cpu",weights_only=True)
    source = json.loads((a.rollout/"inputs.json").read_text())
    if (saved["config"]["shards"] != manifest or source["student_zero_force_gate"] or
            source["student_sha256"] != digest(a.parent.with_name("student_vx_jit.pt"))):
        raise ValueError("Parent, teacher shards or rollout provenance mismatch")
    model = ActiveVxStudent(torch.zeros(144),torch.ones(144))
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    pools, events = windows(a.rollout,model,a.jump)
    base = joined([(h,y) for (s,_),(h,y,_) in shards.items() if s in (142,143)])
    groups = [base]
    for fx in (0,8,-8):
        tracks = pools[142,fx] + pools[143,fx]
        if not tracks:
            raise ValueError(f"No training windows at {fx} N with jump threshold {a.jump}")
        groups.append(joined(tracks))
    a.out.mkdir(parents=True,exist_ok=False)
    config = dict(method="student_event_finetune", train_seeds=[142,143],held_out_seed=144,
                  seed=42,epochs=a.epochs,lr=a.lr,jump_threshold=a.jump,
                  input="history144", target="executed_vx",parent_sha256=digest(a.parent),
                  shards=manifest, rollout=str(a.rollout), events=events,
                  group_frames=[len(h) for h,_ in groups], batch_group_sizes=[256,128,64,64])
    (a.out/"training.json").write_text(json.dumps(config,indent=2))
    for event in events:
        print("idle event",event,flush=True)
    def window_scores(policy):
        result=[]
        with torch.no_grad():
            for (s,fx),tracks in sorted(pools.items()):
                if not tracks:
                    continue
                h,y=joined(tracks)
                err=policy(h)-y
                result.append(dict(seed=s,fx=fx,frames=len(y),rmse=err.square().mean().sqrt().item(),
                                   max_abs_error=err.abs().max().item()))
        return result
    parent=deepcopy(model).requires_grad_(False)
    opt=torch.optim.Adam(model.parameters(),lr=a.lr)
    model.train()
    for epoch in range(1,a.epochs+1):
        total=0.
        batches=torch.randperm(len(base[0])).split(256)
        for idx in batches:
            hs,ys=[base[0][idx]],[base[1][idx]]
            for (h,y),n in zip(groups[1:],(128,64,64)):
                sample=torch.randint(len(h),(n,))
                hs.append(h[sample]); ys.append(y[sample])
            loss=(model(torch.cat(hs))-torch.cat(ys)).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=loss.item()
        print(f"epoch {epoch}/{a.epochs} mixed batch RMSE {(total/len(batches))**.5:.5f}",flush=True)
    model.eval()
    before,after=window_scores(parent),window_scores(model)
    for old,new in zip(before,after):
        if new["seed"]==144:
            print(f"held-out {new['fx']:+g} N window RMSE {old['rmse']:.5f} -> {new['rmse']:.5f}, "
                  f"peak error {old['max_abs_error']:.5f} -> {new['max_abs_error']:.5f}")
    (a.out/"metrics.json").write_text(json.dumps(dict(teacher_shards=evaluate(model,shards),
                                        window_before=before,window_after=after),indent=2,allow_nan=False))
    torch.save(dict(model_state_dict=model.state_dict(),config=config),a.out/"student_vx.pt")
    torch.jit.script(model).save(str(a.out/"student_vx_jit.pt"))
    print("[DONE]",a.out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","parent","rollout","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--lr",type=float,default=1e-5)
    p.add_argument("--jump",type=float,default=.03)
    a=p.parse_args()
    if a.epochs<1 or not 0<a.lr<float("inf") or not 0<a.jump<=.3:
        p.error("Invalid epoch count, learning rate or jump threshold")
    run(a)
