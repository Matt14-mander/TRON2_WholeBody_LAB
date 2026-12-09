"""History-only imitation of executed base velocities and nominal-relative arm targets."""
import argparse
from collections import defaultdict
import hashlib
from itertools import groupby
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from refit_sfyg_vx_history import reconstruct
from sfyg_handle_task import LATERAL_CASES, side_case
from train_sfyg_handle_heads import load_actor


class HandleStudent(nn.Module):
    def __init__(self, history, bounds):
        super().__init__()
        self.register_buffer('mean',history.mean(0))
        self.register_buffer('scale',history.std(0,unbiased=False).clamp_min(1e-3))
        self.register_buffer('bounds',bounds)
        self.net = nn.Sequential(nn.Linear(144,128),nn.ELU(),nn.Linear(128,128),
                                 nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,9))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return self.bounds * torch.tanh(self.net((history-self.mean)/self.scale))


@torch.no_grad()
def read_trials(folder, teacher, actor, contract, turns):
    args = json.loads((folder/'run.json').read_text())['arguments']
    report = json.loads((folder/'evaluation.json').read_text())
    if (report['contract'] != contract or not report['frozen_weights_verified'] or
            report['mode'] != 'eval' or Path(args['teacher_checkpoint']).resolve() != teacher.resolve()
            or args.get('handle_diagnostic') != ('turn_sequences' if turns else None)
            or (args['seed'],args['episodes'],args['num_envs']) != (142,3,4)):
        raise ValueError(f'Unexpected demonstration source: {folder}')
    cases = ([(fx,fy,fy*.25) for fx in (8,-8) for fy in (8,-8)] if turns else
             [(fx,0,0) for fx in (0,8,-8)] + [tuple(side_case(*c)) for c in LATERAL_CASES])
    expected = {(c,e,i) for c in cases for e in range(3) for i in range(4)}
    completed = {(tuple(r['case']),r['episode'],r['environment']) for r in report['reports'] if r['completed']}
    with (folder/'steps.jsonl').open() as stream:
        rows = (json.loads(line) for line in stream)
        for (case,ep), group in groupby(rows,lambda r:(tuple(r['case']),r['episode'])):
            tracks = defaultdict(list)
            for row in group:
                tracks[row['environment']].append(row)
            for i,track in tracks.items():
                key = (case,ep,i)
                expected.remove(key)
                if key not in completed:
                    print('Excluded incomplete demonstration',key)
                    continue
                if len(track)!=1000:
                    raise ValueError(f'Unexpected trajectory length: {key}')
                h = torch.from_numpy(reconstruct(track))
                ref = torch.tensor([r['reference'] for r in track])
                # Verify pre-action history alignment with the original teacher. No reference enters the student.
                torch.testing.assert_close(actor(torch.cat((h,ref),1)),
                                           torch.tensor([r['raw_action'] for r in track]),atol=3e-5,rtol=3e-5)
                nominal = np.median([np.subtract(r['arm_q'],r['arm_error']) for r in track],axis=0)
                arm = torch.tensor(np.array([r['arm_target'] for r in track])-nominal,dtype=torch.float32)
                command = torch.tensor([r['command'] for r in track])
                yield 142+ep,case,h,torch.cat((command,arm),1)
    if expected:
        raise ValueError('Missing demonstration trajectories')


def train(args):
    torch.manual_seed(42)
    torch.set_num_threads(4)
    saved = torch.load(args.teacher,map_location='cpu',weights_only=False)
    if saved.get('development_only') or saved.get('iter')!=8000:
        raise ValueError('Expected the 8000-update production teacher')
    contract = saved['sfyg_active_contract']
    actor = load_actor(saved)
    train_h,train_y = [],[]
    held = defaultdict(list)
    train_cases = set()
    for folder,turns in ((args.base,False),(args.turns,True)):
        for seed,case,h,y in read_trials(folder,args.teacher,actor,contract,turns):
            if seed == 144:
                held[case].append((h,y))
            else:
                train_h.append(h)
                train_y.append(y)
                train_cases.add(case)
    if len(train_cases)!=11 or train_cases != set(held):
        raise ValueError('Need at least one complete training and held-out episode per case')
    history,targets = torch.cat(train_h),torch.cat(train_y)
    bounds = torch.tensor(contract['command_bounds']+[contract['settings']['amplitude']]*6)
    model = HandleStudent(history,bounds)
    optimizer = torch.optim.Adam(model.parameters(),lr=3e-4)
    args.out.mkdir(parents=True,exist_ok=False)
    for epoch in range(1,81):
        total = 0.
        for idx in torch.randperm(len(history)).split(512):
            error = (model(history[idx])-targets[idx])/bounds
            loss = error[:,:3].square().mean()+error[:,3:].square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite imitation loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(idx)
        if epoch==1 or epoch%10==0:
            print(f'epoch {epoch}/80 normalized loss {total/len(history):.6f}',flush=True)
    model.eval()
    path = args.out/'student_jit.pt'
    torch.jit.script(model).save(str(path))
    restored = torch.jit.load(str(path))
    metrics = []
    with torch.no_grad():
        torch.testing.assert_close(restored(history[:20]),model(history[:20]))
        for case,trials in sorted(held.items()):
            x,y = (torch.cat(col) for col in zip(*trials))
            err = restored(x)-y
            rmse = err.square().mean(0).sqrt()
            row = dict(case=case,episodes=len(trials),base_rmse=rmse[:3].tolist(),
                       arm_rmse_rad=err[:,3:].square().mean().sqrt().item())
            print('Seed 144',row)
            metrics.append(row)
    meta = dict(contract=contract,train_seeds=[142,143],held_out_seed=144,frames=len(history),
                teacher_sha256=hashlib.sha256(args.teacher.read_bytes()).hexdigest(),
                jit_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),teacher=str(args.teacher),
                sources=[str(args.base),str(args.turns)],input='history144',output='executed vx vy wz and arm target offsets')
    torch.save(dict(model_state_dict=model.state_dict(),config=meta),args.out/'student.pt')
    (args.out/'training.json').write_text(json.dumps(meta,indent=2))
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
    print('[DONE]',path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('teacher','base','turns','out'):
        parser.add_argument('--'+name,required=True,type=Path)
    train(parser.parse_args())
