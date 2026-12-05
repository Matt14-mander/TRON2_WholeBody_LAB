"""Run with limx Python from the repository root. CPU-only ridge fit."""
import csv
import hashlib
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path("logs/rsl_rl/sfyg_vx_closedloop_Y9XLI8wk")
FORCES = (-8, -6, -4, -2, 0, 2, 4, 6, 8)
RIDGE = 1e-5


def csv_write(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def reconstruct(rows):
    def array(key):
        return np.asarray([r[key] for r in rows], dtype=np.float32)

    err = array("arm_error")
    nominal = np.median(array("arm_q") - err, axis=0)
    frames = np.column_stack((err, array("arm_dq"), array("arm_target") - nominal))
    padded = np.vstack((np.zeros((8, 18), np.float32), frames))
    return np.stack([padded[i:i+8].reshape(-1) for i in range(len(rows))])


def features(trunk, hist, force):
    if np.isscalar(force):
        reference = np.zeros((len(hist), 3), np.float32)
        reference[:, 0] = force / 40
    else:
        reference = force
    obs = torch.from_numpy(np.column_stack((hist, reference)).astype(np.float32))
    z = trunk(obs).double()
    return torch.cat((z, torch.ones_like(z[:, :1])), 1)


def collect(root, trunk, original, fitted):
    samples = defaultdict(list)
    inventory = []
    for group in ("original", "fit_0N", "reference"):
        folder = root/group
        report = json.loads((folder/"evaluation.json").read_text())

        def key(r):
            return r["case"][0], r["episode"], r["environment"]

        stats = {key(r): r for r in report["reports"]}
        if not report["frozen_weights_verified"]:
            raise ValueError(f"{group}: frozen weight check failed")
        trials = defaultdict(list)
        with (folder/"steps.jsonl").open() as stream:
            for line in stream:
                r = json.loads(line)
                trials[key(r)].append(r)
        expected = {(fx,e,i) for fx in (0,8,-8) for e in range(3) for i in range(4)}
        if set(trials) != expected or set(stats) != expected:
            raise ValueError(f"{group}: incomplete trial set")
        worst = 0.
        for k, rows in sorted(trials.items()):
            fx, ep, env = k
            t = np.array([r["time_s"] for r in rows])
            label = f"{group}/{fx:+g}N/seed{142+ep}/env{env}"
            if not stats[k]["completed"] or len(t)!=1000 or not np.allclose(np.diff(t),.02,atol=3e-6):
                raise ValueError(f"{label}: incomplete timeline")
            h = reconstruct(rows)
            refs = np.array([r["reference"] for r in rows])
            native = features(trunk,h,refs) @ (fitted if group=="fit_0N" else original)
            error = (native - torch.tensor([r["native_raw_vx"] for r in rows])).abs().max().item()
            if not np.isfinite(error) or error > 1e-5:
                raise ValueError(f"{label}: replay error {error}")
            worst = max(worst,error)
            masks = {}
            if group == "original" and fx in (0,8):
                masks[f"原稳态{fx:+g}N"] = (np.arange(len(t))>=250) & (np.arange(len(t))<650)
            if group != "original" and fx == 0:
                masks["零力过渡"] = (t>=3) & (t<4)
            if group != "original" and fx:
                applied = np.array([r["applied_wrench"][0] for r in rows])
                if not stats[k]["start_confirmed"]:
                    raise ValueError(f"{label}: no confirmed start")
                start = 3 + stats[k]["start_latency_s"]
                masks[f"行走{fx:+g}N"] = (t>=max(5,start)) & (t<13) & np.isclose(applied,fx,atol=1e-5,rtol=0)
                masks[f"撤力斜坡{fx:+g}N"] = (t>=13) & (t<=15.02) & (abs(applied)>1e-5) & (abs(applied)<abs(fx)-1e-5)
                masks[f"撤力尾段{fx:+g}N"] = (t>=15) & (abs(applied)<1e-5)
            for name, mask in masks.items():
                if not mask.any():
                    raise ValueError(f"{label}: empty {name}")
                split = "valid" if ep==2 else "train"
                samples[split,name].append((label,h[mask]))
                inventory.append(dict(split=split,history=name,track=label,frames=int(mask.sum())))
        print(f"{group} 重放最大差 {worst:.8f}",flush=True)
    return samples, inventory


def fit(trunk, samples, names, parent):
    gram = torch.zeros(parent.numel(),parent.numel(),dtype=torch.float64)
    rhs = torch.zeros_like(parent)
    for name in names:
        tracks = samples["train",name]
        for _,h in tracks:
            weight = .5 / (len(names)*len(tracks)*len(h))
            x0 = features(trunk,h,0)
            gram.addmm_(x0.T,x0,alpha=weight)
            for f in (-8,-4,4,8):
                dx = features(trunk,h,f)-x0
                gram.addmm_(dx.T,dx,alpha=weight/4)
                rhs += weight/4 * dx.sum(0) * (f/40)
    gram.diagonal().add_(RIDGE)
    theta = torch.linalg.solve(gram,rhs+RIDGE*parent).float().double()
    if not theta.isfinite().all():
        raise ValueError("Nonfinite fitted row")
    return theta


def validate(trunk,samples,names,models):
    scores, by_force = [], []
    for name in names:
        for label,h in samples["valid",name]:
            x = {f:features(trunk,h,f) for f in FORCES}
            for model,params in models.items():
                pred = {f:a@params for f,a in x.items()}
                zero = pred[0]
                def rmse(forces):
                    return torch.stack([pred[f]-f/40 for f in forces]).square().mean().sqrt().item()
                scores.append(dict(history=name,track=label,model=model,frames=len(h),
                    zero_mean=zero.mean().item(),zero_rms=rmse([0]),
                    abs_p95=zero.abs().quantile(.95).item(),peak=zero.abs().max().item(),
                    delta_neg=(zero-pred[-8]).mean().item(),delta_pos=(pred[8]-zero).mean().item(),
                    five_rmse=rmse((-8,-4,0,4,8)),interp_rmse=rmse((-6,-2,2,6))))
                for f in FORCES:
                    by_force.append(dict(history=name,track=label,model=model,fx=f,
                        raw_mean=pred[f].mean().item(),rmse=rmse([f])))
    return scores,by_force


@torch.no_grad()
def run(out,log):
    sys.path.insert(0,str(Path("rsl_rl").resolve()))
    from rsl_rl.modules import ActorCritic
    manifest = json.loads((ROOT/"inputs.json").read_text())
    parent = next(Path(k) for k in manifest if "active_teacher_longitudinal" in k)
    old = next(Path(k) for k in manifest if k.endswith("fit_0N_vx_row.pt"))
    for path in (parent,old):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest[str(path)]:
            raise ValueError(f"Hash mismatch: {path}")
    actor = ActorCritic(147,177,9,actor_hidden_dims=[128]*3,critic_hidden_dims=[128]*3,activation="elu").eval()
    actor.load_state_dict(torch.load(parent,map_location="cpu",weights_only=False)["model_state_dict"])
    actor.requires_grad_(False)
    trunk, head = actor.actor[:-1],actor.actor[-1]
    old_row = torch.load(old,map_location="cpu",weights_only=True)
    if old_row["parent_sha256"]!=manifest[str(parent)] or old_row["train_history_N"]!=0:
        raise ValueError("Wrong baseline row")
    original = torch.cat([head.weight[0],head.bias[:1]]).double()
    baseline = torch.cat([old_row["vx_weight"],old_row["vx_bias"].reshape(1)]).double()
    samples,inventory = collect(ROOT,trunk,original,baseline)
    csv_write(out/"inventory.csv",inventory)
    names = sorted({name for _,name in samples})
    theta = fit(trunk,samples,names,original)
    scores,detail = validate(trunk,samples,names,{"fit_0N":baseline,"refit":theta})
    csv_write(out/"validation_by_track.csv",scores)
    csv_write(out/"validation_by_force.csv",detail)
    log("留出 seed=144；拟合 seed=142、143。速度单位 m/s；peak 为各轨迹绝对峰值中的最大值")
    log("历史 来源 模型 zero_mean zero_RMS abs_P95 peak Δ负 Δ正 五档RMSE 插值RMSE")
    for name in names:
        sources = ("全部","fit_0N","reference") if name in ("零力过渡","行走-8N") else ("全部",)
        for source in sources:
            for model in ("fit_0N","refit"):
                rr = [r for r in scores if r["history"]==name and r["model"]==model and
                      (source=="全部" or r["track"].startswith(source+"/"))]
                cols = ("zero_mean","zero_rms","abs_p95","peak","delta_neg","delta_pos","five_rmse","interp_rmse")
                vals = [(max if c=="peak" else np.mean)([r[c] for r in rr]) for c in cols]
                log(f"{name} {source} {model} "+" ".join(f"{v:+.4f}" for v in vals))
    torch.save(dict(parent_sha256=manifest[str(parent)],fit_kind="mixed_history_ridge",
                    train_seeds=[142,143],validation_seed=144,ridge=RIDGE,history_types=names,
                    vx_weight=theta[:-1].float().clone(),vx_bias=theta[-1].float().clone()),
               out/"refit_vx_row.pt")


if __name__=="__main__":
    import traceback
    torch.set_num_threads(4)
    out = Path(tempfile.mkdtemp(prefix="refit_vx_history_",dir=ROOT)).resolve()
    print(f"输出目录 {out}",flush=True)
    with (out/"result.txt").open("w",encoding="utf-8") as stream:
        def log(message):
            print(message,flush=True)
            print(message,file=stream,flush=True)
        try:
            run(out,log)
            log(f"[DONE] {out}")
        except Exception:
            traceback.print_exc(file=stream)
            raise
