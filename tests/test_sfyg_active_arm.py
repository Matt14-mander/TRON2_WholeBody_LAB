"""Active action/history and acceptance regressions; no fixture claims walking."""
import sys
from pathlib import Path
import unittest
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts/rsl_rl'),str(ROOT/'scripts/mujoco')]
from sfyg_active_arm_core import ActiveSettings,execute,probe_action,summarize,validate_probe,PROBE_COMMANDS
from sfyg_teacher_core import History
from sfyg_active_arm_core import longitudinal_tracking

class ActiveArmTests(unittest.TestCase):
    def test_c_zero_weight_matches_fixed_ppo(self):
        from copy import deepcopy
        from types import SimpleNamespace
        from sfyg_active_vx import update
        sys.path.insert(0, str(ROOT/'rsl_rl'))
        from rsl_rl.algorithm.ppo import PPO
        from rsl_rl.modules import ActorCritic
        torch.manual_seed(7)
        actor = ActorCritic(147,177,9,actor_hidden_dims=[16],critic_hidden_dims=[16])
        encoder = SimpleNamespace(num_output_dim=0, encode=lambda x: x[:, :0])
        alg = PPO(8, encoder, actor, schedule='fixed', num_mini_batches=2,
                  num_learning_epochs=2, learning_rate=1e-4, entropy_coef=.001)
        alg.init_storage(8,4,[147],[177],[147],[0],[9])
        with torch.no_grad():
            for _ in range(4):
                obs = torch.randn(8,147)
                alg.act(obs,obs,obs[:,:0],torch.randn(8,177))
                alg.process_env_step(torch.randn(8),torch.zeros(8),{},obs)
            alg.compute_returns(torch.randn(8,177))
        baseline = deepcopy(alg)
        torch.manual_seed(10)
        baseline.update()
        torch.manual_seed(10)
        update(alg, torch.ones(4,8,3), coefficient=0.)
        torch.testing.assert_close(actor.state_dict(),baseline.actor_critic.state_dict())

    def test_c_signed_start_fade_and_partial_reset(self):
        from sfyg_active_vx import StartWeights
        detector = StartWeights(4, 'cpu')
        ref = torch.tensor([.2, -.2, 0., .05])
        idle = torch.zeros(4)
        t = torch.full((4,), 6.)
        for _ in range(9):
            self.assertEqual(detector.step(t, ref, idle).sum(), 1)
        self.assertEqual(detector.step(t, ref, idle).sum(), 3)
        for _ in range(11):
            weights = detector.step(t, ref, ref)
        self.assertAlmostEqual(float(weights[1, 2]), .9)
        for _ in range(30):
            weights = detector.step(t, ref, idle)
        self.assertEqual(weights.sum(), 1)
        detector.step(torch.tensor([0.,6.,6.,6.]), ref, idle)
        for _ in range(10):
            weights = detector.step(t, ref, idle)
        self.assertEqual(weights[0, 1], 1)
        self.assertEqual(weights[1, 2], 0)
        self.assertFalse(detector.step(t+7, ref, idle).any())
        self.assertEqual(detector.step(t+10, idle, idle).sum(), 4)

    def test_c_auxiliary_gradients_and_calibration(self):
        from sfyg_active_vx import auxiliary, calibrate, overshoot
        mu = torch.zeros(4, requires_grad=True)
        loss, _ = auxiliary(mu, torch.tensor([.2,.2,-.2,.2]),
                            torch.tensor([[0.,1,0],[0,1,0],[0,0,.5],[0,0,0]]))
        loss.backward()
        torch.testing.assert_close(mu.grad, torch.tensor([-1.25,-1.25,1.25,0.]))
        self.assertEqual(calibrate([[2.,4.]]*4)['weight'], .25)
        with self.assertRaises(ValueError):
            calibrate([[2.,0.]]*4)
        rows = [dict(time_s=6.,velocity=[-.32])]*100
        self.assertAlmostEqual(overshoot(rows,-8)['overshoot'], .12)

    def test_start_reward_eligibility_reset_and_release(self):
        from sfyg_active_start import StartDetector
        d=StartDetector(5,'cpu')
        fx=torch.tensor([4.,6.,-6.,2.,0.])
        vx=torch.zeros_like(fx)
        eligible=torch.ones_like(fx,dtype=torch.bool)
        for _ in range(9): d.update(fx,vx,eligible)
        self.assertFalse(d.assisting.any())
        d.update(fx,vx,eligible)
        self.assertEqual(d.assisting.tolist(),[True,True,False,False,False])
        torch.testing.assert_close(d.penalty(torch.zeros_like(fx),fx/40),
                                   torch.tensor([-1.,-1.5625,0.,0.,0.]))
        self.assertFalse(d.penalty(torch.full_like(fx,.2),fx/40).any())
        vx[1]=.12
        for _ in range(20): d.update(fx,vx,eligible)
        self.assertEqual(d.assisting.tolist(),[True,False,False,False,False])
        d.reset(torch.tensor([0]))
        self.assertEqual(d.force_ticks.tolist()[:2],[0,30])
        self.assertTrue(d.started[1])
        for _ in range(20): d.update(fx,torch.zeros_like(vx),eligible)
        self.assertFalse(d.assisting[1])
        d.update(fx,vx,~eligible)
        self.assertFalse(d.assisting.any())
        self.assertFalse(d.started.any())

    def test_signed_start_latency_and_restart_metrics(self):
        from sfyg_active_start import start_metrics
        rows=[dict(time_s=i*.02,velocity=[-.12 if 180<=i<250 or 300<=i<650 else 0.,0.,0.])
              for i in range(1000)]
        scored=start_metrics(rows,-6)
        self.assertTrue(scored['start_confirmed'])
        self.assertTrue(.6<scored['start_latency_s']<1.)
        self.assertEqual(scored['stops_before_release'],1)
        self.assertFalse(start_metrics(rows,6)['start_confirmed'])
        self.assertIsNone(start_metrics(rows,0)['start_confirmed'])

    def test_signed_progress_and_release_measurements(self):
        rows=[dict(time_s=7.,velocity=[-.15,0,0],command=[-.18,0,0]),
              dict(time_s=19.,velocity=[0.,0,0],command=[.01,0,0])]
        result=longitudinal_tracking(rows,-8.)
        self.assertTrue(result['force_progress'])
        self.assertEqual(result['plateau_vx'],-.15)
        self.assertEqual(result['tail_vx_rms'],0.)
        self.assertEqual(result['tail_cmd_vx_rms'],.01)
        self.assertFalse(longitudinal_tracking(rows,8.)['force_progress'])
        self.assertFalse(longitudinal_tracking([],0.)['force_progress'])

    def test_longitudinal_cases_execution_and_profile_gate(self):
        s=ActiveSettings(profile='longitudinal').validate()
        self.assertEqual(s.probe_commands, ([0,0,0],[.2,0,0],[-.2,0,0]))
        self.assertEqual(s.force_bounds, [8,0,0])
        self.assertEqual(sorted(w[0] for w in s.evaluation_wrenches), [-8,-4,0,4,8])
        self.assertTrue(all(w[1:]==[0,0] for w in s.evaluation_wrenches))
        raw=torch.ones(2,9); raw[0]*=-1
        q=torch.zeros(2,6)
        cmd,arm=execute(raw,q,q,torch.tensor([[-1.,1.]]*6),s)
        torch.testing.assert_close(cmd,torch.tensor([[-.3,0,0],[.3,0,0]]))
        torch.testing.assert_close(arm,raw[:,3:]*.008)
        c={'settings':{'profile':'longitudinal'}}
        report=dict(contract=c,simulator='isaac',mode='probe',passed=True,frozen_weights_verified=True,
                    reports=[dict(case=v,joint=j,passed=True,completed=True)
                             for v in s.probe_commands for j in range(-2,6)])
        validate_probe(report,c)
        with self.assertRaises(ValueError): validate_probe(report,{'settings':{'profile':'omni'}})
        report['reports'].pop()
        with self.assertRaises(ValueError): validate_probe(report,c)

    def test_training_gate_rejects_wrong_sim_missing_cases_and_failure(self):
        from copy import deepcopy
        report=dict(contract={'test':1},simulator='isaac',mode='probe',passed=True,frozen_weights_verified=True,
            reports=[dict(case=c,joint=j,passed=True,completed=True) for c in PROBE_COMMANDS for j in (-2,0,1,2,3,4,5,-1)])
        validate_probe(report,{'test':1})
        for key,value in [('simulator','mujoco'),('mode','eval'),('contract',{}),('frozen_weights_verified',False)]:
            wrong=deepcopy(report); wrong[key]=value
            with self.assertRaises(ValueError): validate_probe(wrong,{'test':1})
        report['reports'].pop()
        with self.assertRaises(ValueError): validate_probe(report,{'test':1})

    def test_all_nine_channels_execute_and_slew(self):
        nominal=torch.zeros(2,6)
        limits=torch.tensor([[-1.,1.]]*6).expand(2,6,2)
        raw=torch.ones(2,9)*100
        cmd,target=execute(raw,nominal,nominal,limits,ActiveSettings())
        torch.testing.assert_close(cmd,torch.tensor([[.3,.15,.4]]*2))
        torch.testing.assert_close(target,torch.full((2,6),.008))
        for _ in range(100): _,target=execute(raw,target,nominal,limits,ActiveSettings())
        torch.testing.assert_close(target,torch.full((2,6),.15))
        cmd,target=execute(-raw,target,nominal,limits,ActiveSettings())
        self.assertTrue(bool((cmd<0).all())); self.assertTrue(bool((target<.15).all()))

    def test_limits_nonfinite_and_partial_history_reset(self):
        q=torch.zeros(2,6); limits=torch.tensor([[-.05,.05]]*6)
        for _ in range(20): _,q=execute(torch.ones(2,9),q,torch.zeros_like(q),limits,ActiveSettings())
        self.assertLessEqual(q.max().item(),.040001)
        with self.assertRaises(ValueError): execute(torch.full((2,9),float('nan')),q,q,limits,ActiveSettings())
        h=History(2,8,18,'cpu')
        frame=torch.cat((q,q*0,q),-1)
        h.append(frame,1); old=h.data[1].clone()
        h.reset(torch.tensor([0]))
        self.assertFalse(bool(h.data[0].any())); torch.testing.assert_close(h.data[1],old)
        self.assertTrue(bool(h.data[1,-1,12:].any()))

    def test_probe_and_no_false_pass_for_stationary_walking(self):
        s=ActiveSettings()
        self.assertFalse(bool(probe_action(0,-1,[.2,0,0],s).any()))
        self.assertFalse(bool(probe_action(19,-1,[.2,0,0],s).any()))
        rows=[dict(time_s=(i+1)*.02,velocity=[0.,0.,0.],command=[.1,0.,0.],failed=False,
                   tilt_deg=0.,arm_tracking_error=0.,arm_excursion=.15) for i in range(1000)]
        self.assertFalse(summarize(rows,True)['passed'])
        self.assertFalse(summarize(rows[:100],True)['completed'])

if __name__=='__main__': unittest.main()
