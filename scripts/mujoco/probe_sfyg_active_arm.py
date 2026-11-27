"""Frozen robust policy: held/individual/combined arm motion, no extra force."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import mujoco
from sfyg_bridge import ROOT, SFYGBridge
from run_sfyg_cooperate import load_bundle
sys.path.insert(0, str(ROOT/'scripts/rsl_rl'))
from sfyg_active_arm_core import ActiveSettings, execute, probe_action, summarize, contract, PROBE_COMMANDS, ROBUST_POLICY_SHA
from sfyg_teacher_core import fingerprint
from run_sfyg_teacher import termination

def run(args):
    settings = ActiveSettings(amplitude=args.amplitude,profile=args.profile).validate()
    cfg, low = load_bundle(args.bundle_dir)
    if cfg['phase'] != 'robust' or cfg['policy_sha256'] != ROBUST_POLICY_SHA: raise ValueError('Use the official robust_5000 export')
    before = fingerprint(low)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    reports=[]
    bridge = SFYGBridge(cfg, delay_steps=2)
    nominal = torch.tensor(bridge.defaults[10:16], dtype=torch.float32)
    limits = torch.tensor(bridge.model.jnt_range[bridge.joints[10:16]], dtype=torch.float32)
    with torch.inference_mode(), (args.output_dir/'steps.jsonl').open('w') as stream:
        for command in settings.probe_commands:
            for joint in (-2,0,1,2,3,4,5,-1):
                bridge.reset()
                target=nominal.clone()
                rows=[]
                for step in range(1000):
                    raw=probe_action(step*.02,joint,command,settings)
                    cmd,target=execute(raw,target,nominal,limits,settings)
                    obs,hist=bridge.observation()
                    leg=low(torch.tensor(obs[None]),torch.tensor(hist[None]),cmd[None])[0].numpy()
                    bridge.set_action(leg)
                    bridge.target[10:16]=target.numpy()
                    for _ in range(cfg['decimation']): bridge.physics_step()
                    mujoco.mj_forward(bridge.model,bridge.data)
                    bridge.control_steps+=1
                    lin,ang,gravity=bridge.base_state()
                    tilt=float(np.degrees(np.arccos(np.clip(-gravity[2],-1,1))))
                    why=termination(bridge,tilt,.02)
                    q=bridge.data.qpos[bridge.qpos[10:16]]
                    row=dict(time_s=(step+1)*.02,joint=joint,probe_command=command,
                        command=cmd.tolist(),arm_target=target.tolist(),arm_q=q.tolist(),
                        velocity=[float(lin[0]),float(lin[1]),float(ang[2])],tilt_deg=tilt,
                        arm_tracking_error=float(np.max(abs(q-target.numpy()))),
                        arm_excursion=float(np.max(abs(q-nominal.numpy()))),failed=why is not None,reason=why)
                    stream.write(json.dumps(row,allow_nan=False)+'\n'); rows.append(row)
                    if why: break
                result=dict(command=command,joint=joint,**summarize(rows,joint!=-2))
                reports.append(result)
                print('[ACTIVE PROBE]',result,flush=True)
    result=dict(contract=contract(cfg['policy_sha256'],settings),simulator='mujoco',reports=reports,
                passed=all(r['passed'] for r in reports),frozen_weights_verified=before==fingerprint(low),
                hardware_acceptance=False)
    (args.output_dir/'evaluation.json').write_text(json.dumps(result,indent=2))
    if not result['frozen_weights_verified']: raise RuntimeError('Frozen policy changed')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle_dir',type=Path,required=True)
    p.add_argument('--output_dir',type=Path,required=True)
    p.add_argument('--amplitude',type=float,default=.15)
    p.add_argument('--profile',choices=['omni','longitudinal'],default='omni')
    run(p.parse_args())
