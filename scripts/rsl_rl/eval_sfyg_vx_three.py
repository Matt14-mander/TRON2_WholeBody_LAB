"""Run from repository root. Isolated Isaac evaluation processes, no optimizer."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import defaultdict

GROUPS = ('original', 'fit_0N', 'reference')
FORCES = (0., 8., -8.)
PARENT = Path('logs/rsl_rl/sfyg_active_teacher_longitudinal_gpu1_5000_20261127_132341/train/model_5000.pt')
LOW = Path('logs/rsl_rl/sfyg_robust_5000_gpu1_20261027_131013/model_5000.pt')
ROW = Path('logs/rsl_rl/sfyg_active_start_c_20261205_124650_408854828/offline_vx_head_rcyeleO2/fit_0N_vx_row.pt')
PARENT_SHA = 'e82ea19f59d0de2b32395ecf2197fdd63cc9981dbd374d635ec62c1e07a7de7e'
LOW_SHA = '09874b232d6f0b5834724129b24b4a307b84d9395aa408b6440b702ac9266114'


def hashes():
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (PARENT, LOW, ROW)}


def evaluate(root, group, device, row_path=None):
    sys.argv = sys.argv[:1]
    sys.path.insert(0, str(Path('scripts/rsl_rl').resolve()))
    import train_sfyg_active_teacher as entry
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, device=device,
                           kit_args='--/renderer/multiGpu/enabled=false')
    app = launcher.app
    status = 1
    try:
        import torch
        import rsl_rl.modules as modules
        import sfyg_active_arm_env as active
        import sfyg_active_start as start
        from sfyg_teacher_core import fingerprint

        row = torch.load(row_path or ROW, map_location='cpu', weights_only=True)
        if row['parent_sha256'] != PARENT_SHA:
            raise ValueError('Wrong fitted parent')
        if group == 'refit':
            if (row.get('fit_kind') != 'mixed_history_ridge' or row.get('train_seeds') != [142,143]
                    or row.get('validation_seed') != 144):
                raise ValueError('Wrong mixed-history fit')
        elif row.get('train_history_N') != 0:
            raise ValueError('Wrong fitted row')
        actors = []

        original_class = modules.ActorCritic

        class Teacher(original_class):
            def load_state_dict(self, state, **kwargs):
                result = super().load_state_dict(state, **kwargs)
                self.requires_grad_(False)
                if group in ('fit_0N','refit'):
                    head = self.actor[-1]
                    for dst, src in ((head.weight[0], row['vx_weight']),
                                     (head.bias[0], row['vx_bias'])):
                        if dst.shape != src.shape or not torch.isfinite(src).all():
                            raise ValueError('Invalid fitted row')
                        dst.copy_(src)
                actors.append((self, fingerprint(self)))
                return result

        class EvalEnv(active.ActiveEnv):
            def __init__(self, **kwargs):
                # entry.main already imported Teacher. The low loader imports
                # ActorCritic separately during environment construction.
                modules.ActorCritic = original_class
                super().__init__(**kwargs)

            def step(self, actions):
                native = actions[:, 0].clone()
                if group == 'reference':
                    actions = actions.clone()
                    actions[:, 0] = active.controller(self).reference()[:, 0]
                result = super().step(actions)
                result[-1]['teacher_state']['native_raw_vx'] = native
                return result

        # Overrides are scoped to this evaluation subprocess.
        modules.ActorCritic = Teacher
        active.ActiveEnv = EvalEnv
        start.EVAL_FX = FORCES
        args = argparse.Namespace(mode='eval', profile='longitudinal', start_ab='A',
                                  comparison_group=group, amplitude=.15, num_envs=4,
                                  episodes=3, seed=142, max_iterations=1, save_interval=1,
                                  low_checkpoint=str(LOW), teacher_checkpoint=str(PARENT),
                                  output_dir=str(root/group), device=device)
        entry.main(args, app)
        if len(actors) != 1 or fingerprint(actors[0][0]) != actors[0][1]:
            raise RuntimeError('Teacher freeze check failed')
        (root/group/'teacher_fingerprint.txt').write_text(actors[0][1])
        status = 0
    except BaseException:
        import traceback
        traceback.print_exc()
    finally:
        app.app.post_quit(status)
        app.close()
    raise SystemExit(status)


def metrics(r, rows, group, gated=False):
    import numpy as np
    fx = r['case'][0]
    t, raw, cmd, ref, vx = np.asarray(rows).T
    if not np.isfinite(rows).all() or (np.diff(t) <= 0).any():
        raise ValueError('Invalid frames')
    expected = ref if group == 'reference' else raw.clip(-.3, .3)
    if gated:
        expected = np.where(ref == 0, 0., expected)
    # Pre-step settle mask can extend through the sample stamped 3.00 s.
    np.testing.assert_allclose(cmd[t > 3.01], expected[t > 3.01], atol=1e-6)
    latency = r['start_latency_s']
    post = (t >= max(5., 3.+latency)) & (t < 13.) if latency is not None else t < 0
    after = (t >= 3.+latency) & (t < 13.) if latency is not None else t < 0
    hold = (t >= 5.) & (t < 13.)
    u = raw[post]
    def avg(x):
        return float(x.mean()) if x.size else None
    ema = 0.
    peak = 0.
    for time, v in zip(t, vx):
        ema += .2*(v-ema)
        if 3 <= time < 13:
            peak = max(peak, np.sign(fx)*ema if fx else abs(ema))
    return dict(group=group, fx=fx, seed=142+r['episode'], env=r['environment'],
                complete=r['completed'], start=r['start_confirmed'], latency=latency,
                restops=r['stops_before_release'], idle=r['zero_force_motion'],
                hold_raw=avg(raw[hold]), hold_cmd=avg(cmd[hold]), last_vx=r['last2s_plateau_vx'],
                rmse=r['force_tracking_rmse'][0] if hold.any() else None,
                post_s=len(u)*.02, post_raw=avg(u), post_bias=avg(u-fx/40),
                post_std=float(u.std()) if len(u) else None,
                drift=float(u[-50:].mean()-u[:50].mean()) if len(u)>=100 else None,
                raw_reverse_pct=avg(100.*(raw[after]*fx<0)),
                cmd_reverse_pct=avg(100.*(cmd[after]*fx<0)),
                clip_pct=avg(100.*(abs(cmd[after])>=.3-1e-6)),
                overshoot=max(0.,peak-abs(fx)/40) if fx else None,
                release=r['release_stable'], tail_vx=r['tail_vx_rms'],
                tail_cmd=r['tail_cmd_vx_rms'], arm_peak=r['max_arm_tracking_error_rad'])


def summarize(root):
    from statistics import mean, median
    results = []
    expected = {(f,e,i) for f in FORCES for e in range(3) for i in range(4)}
    def key(r):
        return r['case'][0], r['episode'], r['environment']
    for group in GROUPS:
        folder = root/group
        report = json.loads((folder/'evaluation.json').read_text())
        reports = report['reports']
        if not report['frozen_weights_verified'] or len(reports)!=36 or set(map(key,reports))!=expected:
            raise ValueError('Incomplete evaluation or frozen weight mismatch')
        frames = defaultdict(list)
        with (folder/'steps.jsonl').open() as stream:
            for line in stream:
                r = json.loads(line)
                frames[key(r)].append((r['time_s'], r['native_raw_vx'], r['command'][0],
                                       r['reference'][0], r['velocity'][0]))
        for r in reports:
            rows = frames[key(r)]
            if r['completed'] and len(rows)!=1000:
                raise ValueError('Truncated log')
            results.append(metrics(r,rows,group,'teacher_vx_execution' in report['contract']))
    with (root/'episodes.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    lines = []
    for title, fields in [
        ('Motion', 'start latency restops hold_cmd last_vx rmse overshoot worst release tail_vx tail_cmd idle'),
        ('Native actor', 'hold_raw post_n post_s post_raw post_bias post_std drift_n drift abs_drift raw_reverse_pct cmd_reverse_pct clip_pct'),
    ]:
        lines.extend([title, 'group Fx complete '+fields])
        for fx in FORCES:
            for group in GROUPS:
                trials = [r for r in results if r['group']==group and r['fx']==fx and r['complete']]
                values = [group, str(fx), f'{len(trials)}/12']
                for field in fields.split():
                    name = {'worst':'overshoot','abs_drift':'drift','drift_n':'drift','post_n':'post_raw'}.get(field,field)
                    x = [r[name] for r in trials if r[name] is not None and (field!='post_s' or r['post_s']>0)]
                    if field in ('post_n','drift_n'):
                        values.append(str(len(x)))
                    elif not x:
                        values.append('--')
                    elif field in ('start','release','idle'):
                        values.append(f'{sum(x)}/12')
                    elif field=='restops':
                        values.append(str(sum(x)))
                    else:
                        fn = {'latency':median,'worst':max}.get(field,mean)
                        values.append(f'{fn(list(map(abs,x)) if field=="abs_drift" else x):.4f}')
                lines.append(' '.join(values))
    output = '\n'.join(lines)
    (root/'comparison.txt').write_text(output+'\n')
    print(output, flush=True)


def paired_report(root):
    with (root/'episodes.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    fields = ('complete','idle','start','latency','restops','clip_pct','overshoot',
              'last_vx','release','tail_vx','tail_cmd')
    paired = defaultdict(dict)
    for r in rows:
        paired[(float(r['fx']),int(r['seed']),int(r['env']))][r['group']] = r
    entries = []
    for (fx,seed,env), groups in sorted(paired.items()):
        record = dict(fx=fx,seed=seed,env=env)
        for group in ('fit_0N','reference','refit'):
            for field in fields:
                record[f'{group}_{field}'] = groups[group][field]
        entries.append(record)
    with (root/'paired.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


def refit_only(root, baseline, row_path, device):
    global GROUPS
    GROUPS = ('fit_0N','reference','refit')
    previous = json.loads((baseline/'inputs.json').read_text())
    before = hashes()
    if before != previous or before[str(PARENT)] != PARENT_SHA or before[str(LOW)] != LOW_SHA:
        raise ValueError('Baseline input hashes do not match')
    row_hash = hashlib.sha256(row_path.read_bytes()).hexdigest()
    for group in GROUPS[:2]:
        folder = baseline/group
        cfg = json.loads((folder/'run.json').read_text())['arguments']
        if (cfg['seed'],cfg['num_envs'],cfg['episodes'],cfg['comparison_group']) != (142,4,3,group):
            raise ValueError(f'Unexpected baseline sampling: {group}')
        (root/group).symlink_to(folder.resolve(),target_is_directory=True)
    (root/'inputs.json').write_text(json.dumps({**before,str(row_path):row_hash},indent=2))
    subprocess.run([sys.executable,'-u',__file__,str(root),'refit',str(row_path)],check=True)
    fingerprint = (root/'refit/teacher_fingerprint.txt').read_text()
    if fingerprint in [(root/g/'teacher_fingerprint.txt').read_text() for g in GROUPS[:2]]:
        raise ValueError('Refit did not produce distinct teacher weights')
    if hashes()!=before or hashlib.sha256(row_path.read_bytes()).hexdigest()!=row_hash:
        raise ValueError('Input weights changed')
    summarize(root)
    paired_report(root)
    print('[DONE]',root,flush=True)


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    device = os.environ.get('DEVICE','cuda:1')
    if len(sys.argv)==5 and sys.argv[2]=='--refit-only':
        refit_only(root,Path(sys.argv[3]).resolve(),Path(sys.argv[4]).resolve(),device)
        raise SystemExit(0)
    if len(sys.argv)==4 and sys.argv[2]=='refit':
        evaluate(root,'refit',device,Path(sys.argv[3]))
    if len(sys.argv)==3:
        evaluate(root,sys.argv[2],device)
    before = hashes()
    if before[str(PARENT)]!=PARENT_SHA or before[str(LOW)]!=LOW_SHA:
        raise ValueError('Wrong parent or robust checkpoint')
    (root/'inputs.json').write_text(json.dumps(before,indent=2))
    signatures = {}
    for group in GROUPS:
        print('[RUN]',group,flush=True)
        subprocess.run([sys.executable,'-u',__file__,str(root),group],check=True)
        signatures[group] = (root/group/'teacher_fingerprint.txt').read_text()
    if hashes()!=before or signatures['original']!=signatures['reference'] or signatures['original']==signatures['fit_0N']:
        raise RuntimeError('Weight verification failed')
    summarize(root)
    print('[DONE]',root,flush=True)
