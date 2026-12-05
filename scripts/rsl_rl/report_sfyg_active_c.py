"""Matched closed-loop cases and counterfactual sweep on shared parent histories."""
import json
from pathlib import Path
from statistics import mean, median
import sys

import torch

from sfyg_active_start import EVAL_FX


def report(folder):
    data = json.loads((folder/'evaluation.json').read_text())
    rows = data['reports']
    expected = {(f, e, i) for f in EVAL_FX for e in range(3) for i in range(4)}
    keys = {(r['case'][0], r['episode'], r['environment']) for r in rows}
    if not data['frozen_weights_verified'] or keys != expected or len(rows) != len(expected):
        raise ValueError(f'Invalid paired evaluation: {folder}')
    for fx in sorted(EVAL_FX):
        complete = [r for r in rows if r['case'][0] == fx and r['completed']]
        times = [r['start_latency_s'] for r in complete if r['start_confirmed']]

        def count(key):
            return sum(r[key] for r in complete)

        def avg(key):
            return round(mean(r[key] for r in complete), 4) if complete else '--'

        print(folder.name, fx, len(complete), count('passed'), len(times) if fx else '--',
              median(times) if times else '--', count('stops_before_release'),
              avg('last2s_plateau_vx'),
              round(mean(r['force_tracking_rmse'][0] for r in complete), 4) if complete else '--',
              avg('overshoot'), round(max(r['overshoot'] for r in complete), 4) if complete else '--',
              count('release_stable'), avg('tail_vx_rms'), avg('tail_cmd_vx_rms'),
              count('zero_force_motion') if not fx else '--', avg('max_arm_tracking_error_rad'),
              avg('max_arm_excursion_rad'))


@torch.no_grad()
def main(root, parent):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'rsl_rl'))
    from rsl_rl.modules import ActorCritic

    torch.set_num_threads(1)
    actor = ActorCritic(147, 177, 9, actor_hidden_dims=[128]*3, critic_hidden_dims=[128]*3,
                        activation='elu').eval()
    stages = ('original', '50', '100', '200')
    print('12 trials per row; counts and means use completed trials only. Units: s, m/s, rad.')
    print('stage Fx complete pass starts latency_median restops last2s_vx plateau_RMSE '
          'overshoot_mean overshoot_worst release tail_vx_RMS tail_cmd_RMS idle_motion arm_peak_error arm_excursion')
    for stage in stages:
        report(root/stage)

    shared = torch.load(root/'original/shared_inputs.pt', map_location='cpu', weights_only=True)
    print('stage history_N frames raw(-8) raw(-4) raw(0) raw(+4) raw(+8)')
    for stage in stages:
        path = parent if stage == 'original' else root/'train_C'/f'model_{stage}.pt'
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['iter'] != (5000 if stage == 'original' else int(stage)):
            raise ValueError(f'Unexpected update count: {path}')
        actor.load_state_dict(saved['model_state_dict'])
        for history in (0, 8):
            rows = shared[history]
            obs = rows[:, :-1].clone()
            if stage == 'original':
                torch.testing.assert_close(actor.act_inference(obs)[:, 0], rows[:, -1], atol=1e-5, rtol=1e-5)
            values = []
            for fx in (-8, -4, 0, 4, 8):
                obs[:, -3] = fx/40
                values.append(round(actor.act_inference(obs)[:, 0].mean().item(), 5))
            print(stage, history, len(rows), *values)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
