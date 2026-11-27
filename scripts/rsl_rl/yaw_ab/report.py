"""Compare identical nominal Isaac cases; latency is measured from command onset."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def score(rows, case):
    t = np.asarray([r['time_s'] for r in rows])
    dt = .02
    if not np.allclose(t, np.arange(1,len(rows)+1)*dt, atol=1e-5, rtol=0):
        raise ValueError('Missing or unordered control frames')
    start = np.round(t-dt, 6)
    cmd = np.asarray([r['command'] for r in rows])
    vel = np.asarray([[*r['velocity'][:2], r['yaw_rate']] for r in rows])
    feet = np.asarray([r['force_z'] for r in rows])
    if not all(np.isfinite(a).all() for a in (vel,cmd,feet)):
        raise ValueError('Nonfinite evaluation frame')
    axis = 1 if case == 'side_pos' else 2
    target = {'side_pos':.15, 'direct_neg':-.3, 'direct_pos':.3, 'handoff':-.3}[case]
    expected = np.zeros_like(cmd)
    onset = 5 if case == 'handoff' else 3
    expected[(start>=onset)&(start<15),axis] = target
    if case == 'handoff':
        expected[start<5,2] = -.6
    if not np.allclose(cmd,expected,atol=1e-5):
        raise ValueError(f'{case}: executed command differs from evaluation schedule')
    drive = (start>=onset)&(start<15)
    speed = vel[drive,axis]
    window = round(.5/dt)
    latency = None
    if len(speed)>=window:
        signed = np.convolve(speed*np.sign(target),np.ones(window)/window,'valid')
        hits = np.flatnonzero(signed > abs(target)/2)
        if hits.size:
            latency = round((int(hits[0])+window)*dt,3)
    rest = (start>=2)&(start<3)
    limits = np.array([.05,.05,.1])
    from_rest = bool(rest.sum()==50 and np.all(np.sqrt((vel[rest]**2).mean(0))<limits))
    plateau = (start>=12)&(start<15)
    tail = start>=18
    complete = bool(rows[-1]['timeout'] and len(rows)==1000)
    end_speed = vel[plateau,axis]
    tail_rms = np.sqrt((vel[tail]**2).mean(0)) if tail.any() else None
    stopped = bool(complete and np.all(tail_rms<limits))
    lifts = np.zeros_like(feet,dtype=bool)
    lifts[1:] = (feet[:-1]>5)&(feet[1:]<=5)
    handoff_held = None
    if case == 'handoff':
        fast = (start>=4.5)&(start<5)
        handoff_held = bool(complete and vel[fast,2].mean()<-.3 and np.all(signed>.15))
    return dict(complete=complete, from_rest=from_rest if case!='handoff' else None,
                start_success=from_rest and latency is not None if case!='handoff' else None,
                latency_s=latency if case!='handoff' and from_rest else None,
                handoff_held=handoff_held,
                plateau_speed=float(end_speed.mean()) if end_speed.size else None,
                plateau_rmse=float(np.sqrt(((end_speed-target)**2).mean())) if end_speed.size else None,
                plateau_progress=complete and float(end_speed.mean())/target>.5,
                plateau_releases=lifts[plateau].sum(0).tolist(), release_stable=stopped,
                tail_velocity_rms=tail_rms.tolist() if tail_rms is not None else None)


def main(root, episodes):
    results = []
    for group in ('original','A','B'):
        for case in ('direct_neg','direct_pos','handoff','side_pos'):
            by_ep = defaultdict(list)
            path = root/'eval'/group/case/'evaluation_steps.jsonl'
            with path.open() as stream:
                for line in stream:
                    r=json.loads(line)
                    by_ep[r['episode']].append(r)
            if set(by_ep)!=set(range(episodes)):
                raise ValueError(f'Incomplete case set in {path}')
            batch=[dict(group=group,case=case,episode=i,**score(rows,case)) for i,rows in sorted(by_ep.items())]
            results.extend(batch)
            delays=[r['latency_s'] for r in batch if r['start_success']]
            startup=(f"{sum(bool(r['start_success']) for r in batch)}/{episodes}" if case!='handoff' else 'n/a')
            median=f'{np.median(delays):.2f}s' if delays else '--'
            speeds=[r['plateau_speed'] for r in batch if r['complete']]
            speed=f'{np.mean(speeds):+.4f}' if speeds else '--'
            errors=[r['plateau_rmse'] for r in batch if r['complete']]
            rmse=f'{np.mean(errors):.4f}' if errors else '--'
            handoff = f' handoff_held={sum(r["handoff_held"] for r in batch)}/{episodes}' if case=='handoff' else ''
            print(f'{group:8} {case:11} start={startup} latency(median)={median} '
                  f'complete={len(speeds)}/{episodes} plateau_speed={speed} rmse={rmse} '
                  f'plateau_pass={sum(r["plateau_progress"] for r in batch)}/{episodes} '
                  f'release={sum(r["release_stable"] for r in batch)}/{episodes}{handoff}')
    (root/'comparison.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--episodes',type=int,required=True)
    args=parser.parse_args()
    main(args.root,args.episodes)
