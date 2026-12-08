"""Fit calibrated base-command labels on the randomly initialized actor's features."""
from collections import defaultdict
from itertools import groupby
import json

import numpy as np
import torch

from refit_sfyg_vx_history import features, reconstruct
from sfyg_handle_task import LATERAL_CASES, side_case


@torch.no_grad()
def fit(actor, folder, contract):
    run = json.loads((folder/'run.json').read_text())
    report = json.loads((folder/'evaluation.json').read_text())
    if (report['mode'] != 'eval' or report['contract'] != contract or
            not report['frozen_weights_verified'] or run['arguments']['seed'] != 142):
        raise ValueError('Prewarm data must be the matching seed-142 handle evaluation')
    cases = [(fx,0.,0.) for fx in (0.,8.,-8.)] + [tuple(side_case(*c)) for c in LATERAL_CASES]
    expected = {(c,e,i) for c in cases for e in (0,1) for i in range(4)}
    completed = {(tuple(r['case']),r['episode'],r['environment']) for r in report['reports'] if r['completed']}
    if not expected <= completed:
        raise ValueError('Missing completed training trajectories')
    head = actor[-1]
    # CPU accumulation keeps the simulator GPU free and uses float64 for the ridge solve.
    from copy import deepcopy
    trunk = deepcopy(actor[:-1]).cpu().eval()
    gram = torch.zeros(head.in_features+1,head.in_features+1,dtype=torch.double)
    rhs = torch.zeros(head.in_features+1,3,dtype=torch.double)
    target_sum_sq = torch.zeros(3,dtype=torch.double)
    frames = 0
    with (folder/'steps.jsonl').open() as stream:
        records = (json.loads(line) for line in stream)
        for (case,ep),group in groupby(records,lambda r:(tuple(r['case']),r['episode'])):
            if ep not in (0,1):
                continue
            tracks = defaultdict(list)
            for row in group:
                tracks[row['environment']].append(row)
            for i,rows in tracks.items():
                expected.remove((case,ep,i))
                if len(rows)!=1000:
                    raise ValueError('Incomplete trajectory')
                ref = np.asarray([r['reference'] for r in rows],dtype=np.float32)
                x = features(trunk,reconstruct(rows),ref)
                y = torch.from_numpy(ref).double()
                y[:,1] *= 1.25
                gram.addmm_(x.T,x)
                rhs.addmm_(x.T,y)
                target_sum_sq += y.square().sum(0)
                frames += len(rows)
    if expected:
        raise ValueError('Missing trajectories in steps.jsonl')
    ridge = 1e-7
    weights = torch.linalg.solve(gram + (frames*ridge)*torch.eye(len(gram),dtype=gram.dtype),rhs)
    if not torch.isfinite(weights).all():
        raise ValueError('Nonfinite supervised velocity weights')
    head.weight[:3].copy_(weights[:-1].T)
    head.bias[:3].copy_(weights[-1])
    sse = ((weights*(gram@weights)).sum(0)-2*(weights*rhs).sum(0)+target_sum_sq)
    return dict(train_seeds=[142,143],frames=frames,ridge=ridge,
                training_rmse_vx_vy_wz=(sse.clamp_min(0)/frames).sqrt().tolist())
