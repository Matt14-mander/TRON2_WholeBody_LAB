import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rsl_rl/yaw_ab'))
from yaw_commands import command_class, targets
from report import score
from paired_lr import paired_rates


def test_pair_actual_adam_steps(tmp_path):
    for group in ('A','B'):
        output=tmp_path/group
        output.mkdir()
        p=torch.nn.Parameter(torch.tensor(1.))
        opt=torch.optim.Adam([p],lr=.001)
        alg=SimpleNamespace(optimizer=opt,extra_optimizer=None)
        with paired_rates(alg,group,output):
            for rate in (.001,.0007,.0009):
                opt.param_groups[0]['lr']=rate if group=='A' else .01
                p.grad=torch.ones_like(p)
                opt.step()
                assert opt.param_groups[0]['lr']==rate
        assert (output/'optimizer_rates.json').read_bytes()==(tmp_path/'A/optimizer_rates.json').read_bytes()


class BaseSampler:
    def __init__(self, cfg, env):
        self._env = env
        self.device = 'cpu'
        self.num_envs = 256
        self.command_counter = torch.zeros(self.num_envs)
        self.vel_command_b = torch.zeros(self.num_envs,3)
        self.is_heading_env = torch.zeros(self.num_envs,dtype=torch.bool)
        self.is_standing_env = self.is_heading_env.clone()
        self.robot = SimpleNamespace(data=SimpleNamespace(root_lin_vel_b=torch.zeros(256,3),
                                                          root_ang_vel_b=torch.zeros(256,3)))

    def _resample_command(self, ids):
        self.vel_command_b[ids] = .12
        self.is_heading_env[ids] = True
        self.is_standing_env[ids] = False

    def _update_command(self):
        self.vel_command_b[self.is_heading_env,2] = .23
        self.vel_command_b[self.is_standing_env] = 0


def test_mixed_training_and_partial_resets():
    env=SimpleNamespace(common_step_counter=1000,step_dt=.02)
    term=command_class(BaseSampler,'B',42)(None,env)
    ids=torch.arange(256)
    term._resample_command(ids)
    term.command_counter+=1
    mask=term.selected.clone()
    assert 0 < mask.sum() < len(ids)
    assert term.is_standing_env[mask].all()
    term.robot.data.root_lin_vel_b[mask,0]=.1
    for _ in range(150):
        env.common_step_counter+=1
        term._update_command()
    assert term.is_standing_env[mask].all()
    term.robot.data.root_lin_vel_b.zero_()
    for _ in range(25):
        env.common_step_counter+=1
        term._update_command()
    term._resample_command(ids)  # ordinary resampling must not restart the yaw sequence
    term._update_command()
    assert torch.equal(mask,term.selected)
    assert not term.is_heading_env[mask].any()
    assert not term.is_standing_env[mask].any()
    assert set(term.rate[mask].tolist())==set(torch.tensor([-.4,-.3,-.2,.2,.3,.4]).tolist())
    assert torch.equal(term.vel_command_b[mask,2],term.rate[mask])
    assert not term.vel_command_b[mask,:2].any()
    torch.testing.assert_close(term.vel_command_b[~mask],torch.tensor([.12,.12,.23]).expand((~mask).sum(),3))
    term.command_counter[:2]=0
    term._resample_command(ids[:2])
    assert term.started[:2].eq(1175).all() and term.started[2:].eq(1000).all()
    env.common_step_counter=1775
    term._update_command()
    assert not term.vel_command_b[2:][mask[2:]].any()


def test_evaluation_windows_and_start_failures():
    t=torch.arange(1000)*.02
    for case in ('direct_neg','direct_pos','handoff','side_pos'):
        rate=torch.full_like(t,.3 if case=='direct_pos' else -.3)
        cmd=targets(case,t,rate).tolist()
        rows=[dict(time_s=(i+1)*.02, command=c, velocity=[0,c[1],9],yaw_rate=c[2],
                   force_z=[20,20],timeout=i==999) for i,c in enumerate(cmd)]
        r=score(rows,case)
        assert r['complete'] and r['release_stable'] and r['plateau_progress']
        assert np.isclose(r['plateau_rmse'],0,atol=1e-7)
        if case!='handoff':
            assert r['start_success'] and r['latency_s']==.5
        if case=='direct_neg':
            for row in rows: row['yaw_rate']=0.
            assert not score(rows,case)['start_success']
            assert not score(rows[:100],case)['complete']
