"""Independent bounded active-arm baseline: Isaac probe -> fresh teacher -> eval."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from statistics import mean
from pathlib import Path
import shutil
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'rsl_rl'),str(ROOT/'exts/bipedal_locomotion'),str(ROOT/'scripts/mujoco')]

def write(path,value):
    path.write_text(json.dumps(value,indent=2,default=str,allow_nan=False),encoding='utf-8')

def compatible_active_weights(saved, current):
    previous = saved.get('sfyg_active_contract')
    if saved.get('development_only') or not isinstance(previous, dict):
        return False
    if previous == current:
        return True
    # The preceding actor used identical features and outputs. Only the downstream
    # execution rule changed. Keep all remaining contract and source checks exact.
    legacy = deepcopy(current)
    hashes = legacy['implementation_sha256']
    old_hashes = previous.get('implementation_sha256', {})
    if old_hashes.get('sfyg_active_arm_core.py') == '23004e760299712b6de24299a95939b6be99fc80a306bd53708b2c3f1f6a997d':
        hashes['sfyg_active_arm_core.py'] = old_hashes['sfyg_active_arm_core.py']
    old_env = old_hashes.get('sfyg_active_arm_env.py')
    if old_env == '273b2770c5281d263a2170acca57b6e73a44286052d599e7caff1723ea948d44':
        hashes['sfyg_active_arm_env.py'] = old_env
        return previous == legacy
    legacy.pop('teacher_vx_execution', None)
    if old_env not in ('d04e90f8d40acf6def5fb0c87df51c43efd16d9d7d11e7909068f531c7fc8e5e',
                       'a7f10ed8c082590180655265cee35ff352cc9b7a29b1e268df40f2b3a5fc36df'):
        return False
    hashes['sfyg_active_arm_env.py'] = old_env
    return previous == legacy

def restore_omni(runner, saved, current, target):
    step = saved.get('iter', 0)
    if (saved.get('development_only') or saved.get('sfyg_active_contract') != current
            or not 0 < step < target or not saved.get('optimizer_state_dict')):
        raise ValueError('Expected a matching production PPO checkpoint below the cumulative target')
    runner.alg.actor_critic.load_state_dict(saved['model_state_dict'],strict=True)
    runner.alg.optimizer.load_state_dict(saved['optimizer_state_dict'])
    if any(group['lr'] != runner.alg.learning_rate for group in runner.alg.optimizer.param_groups):
        raise ValueError('Restored optimizer does not match the fixed omni learning rate')
    runner.current_learning_iteration = step
    # The generic runner saves using zero-based loop indices. Log completed updates instead.
    runner.save_interval = target + 1


def main(args,app):
    import torch
    from sfyg_active_arm_core import ActiveSettings,contract,probe_action,summarize,ROBUST_CHECKPOINT_SHA,validate_probe
    from sfyg_active_arm_core import longitudinal_tracking
    from sfyg_active_start import configure_training_reward, start_metrics, EVAL_FX, START_CONFIG
    from sfyg_active_arm_env import ActiveEnvCfg,ActiveEnv,controller
    from sfyg_teacher_core import fingerprint,runner_config,initialize_teacher,export_teacher
    from bipedal_locomotion.controllers.paint_payload import create_payload_asset
    from bipedal_locomotion.controllers.sfyg_reset import verify_source
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runner import OnPolicyRunner
    from rsl_rl.modules import ActorCritic
    if min(args.num_envs,args.max_iterations,args.episodes,args.save_interval)<1: raise ValueError('Positive counts required')
    if args.mode=='smoke' and (args.num_envs>16 or args.max_iterations>2):
        raise ValueError('Smoke limited to <=16 envs and <=2 updates; never a training acceptance')
    s=ActiveSettings(amplitude=args.amplitude,profile=args.profile).validate()
    if args.start_ab and (s.profile!='longitudinal' or args.mode not in ('train','eval','smoke')):
        raise ValueError('Start A/B requires longitudinal training or evaluation')
    if args.start_ab and args.mode=='train' and not args.teacher_checkpoint:
        raise ValueError('Both fine-tunes require the same parent active teacher checkpoint')
    handle = getattr(args, 'handle_omni', False)
    resume = getattr(args, 'resume_omni', False)
    if resume and not (handle and args.mode=='train' and args.teacher_checkpoint):
        raise ValueError('--resume_omni requires --mode train --handle_omni --teacher_checkpoint')
    student = getattr(args,'student_jit',None)
    if student and (not handle or args.mode!='eval' or args.teacher_checkpoint or args.handle_diagnostic
                    or args.export_student_vx or args.walk_turn_video or args.walk_turn_view):
        raise ValueError('--student_jit requires standalone handle evaluation')
    scratch_data = getattr(args, 'scratch_prewarm', None)
    if scratch_data and (args.mode != 'train' or not handle or args.teacher_checkpoint):
        raise ValueError('--scratch_prewarm requires omni handle training without a teacher checkpoint')
    diagnostic = getattr(args, 'handle_diagnostic', None)
    walk_video = getattr(args,'walk_turn_video',False)
    walk_view = getattr(args,'walk_turn_view',False)
    if walk_view and (walk_video or args.headless):
        raise ValueError('--walk_turn_view requires GUI mode without video recording')
    if (walk_video or walk_view) and not (handle and args.mode=='eval' and args.num_envs==args.episodes==1 and not diagnostic):
        raise ValueError('Walk-turn demo requires one-env one-episode handle evaluation')
    if diagnostic and (not handle or args.mode != 'eval'):
        raise ValueError('--handle_diagnostic requires --mode eval --handle_omni')
    if handle and (s.profile != 'omni' or (args.mode == 'train' and not (args.teacher_checkpoint or scratch_data))):
        raise ValueError('Handle training requires omni and either a longitudinal parent or --scratch_prewarm')
    if args.teacher_checkpoint and args.mode=='train' and not (args.start_ab or handle):
        raise ValueError('Warm-start training requires --start_ab or --handle_omni')
    source_core=verify_source(ROOT)
    out=Path(args.output_dir).resolve(); out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(args.seed)
    cfg=ActiveEnvCfg(); cfg.active_settings=asdict(s)
    if handle:
        import sfyg_handle_task as handles
        import sfyg_calibrated_probe as calibration
        ActiveEnv = handles.configure(cfg)
        if diagnostic == 'front_right':
            class TerminalEnv(ActiveEnv):
                def _reset_idx(self, ids):
                    tm = getattr(self, 'termination_manager', None)
                    if tm is not None:
                        self.end_reasons = {int(i): [n for n in tm.active_terms if bool(tm.get_term(n)[i])]
                                            for i in ids.tolist()}
                    super()._reset_idx(ids)
            ActiveEnv = TerminalEnv
    cfg.actions.transport.gate_teacher_vx = args.mode != 'probe' and not student
    export_labels = getattr(args, 'export_student_vx', False)
    if export_labels and args.mode != 'eval':
        raise ValueError('--export_student_vx requires a teacher evaluation')
    eval_fx = getattr(args, 'eval_fx', None)
    if eval_fx is not None and (args.mode != 'eval' or not args.start_ab or
                                any(f not in EVAL_FX for f in eval_fx) or len(set(eval_fx)) != len(eval_fx)):
        raise ValueError('--eval_fx requires distinct supported longitudinal --start_ab eval forces')
    if args.mode in ('train','smoke') and args.start_ab=='B':
        configure_training_reward(cfg)
    cfg.scene.num_envs=args.num_envs; cfg.sim.device=args.device; cfg.seed=args.seed
    cfg.actions.transport.low_path=str(Path(args.low_checkpoint).resolve())
    cfg.scene.robot.spawn.usd_path=create_payload_asset(cfg.scene.robot.spawn.usd_path,
        out/'robot_payload.usdc',mass=.5,dimensions=(.20,.12,.08),offset=(.15,0.,0.))
    if walk_video or walk_view:
        cfg.viewer.origin_type = 'asset_root'
        cfg.viewer.asset_name = 'robot'
    env=ActiveEnv(cfg=cfg,render_mode='rgb_array') if walk_video else ActiveEnv(cfg=cfg)
    runner=None
    try:
        term=controller(env)
        if term.low_cfg['phase']!='robust' or term.low_sha!=ROBUST_CHECKPOINT_SHA:
            raise ValueError('Only the original official robust_5000 permitted')
        before=fingerprint(term.low)
        c=contract(term.low_sha,s)
        c['teacher_vx_execution']='true interval Fx == 0 sets only executed vx to zero; direct low-level probes bypass'
        c['low_hash_kind']='checkpoint_sha256'
        c['environment_settings']=dict(payload_mass=.5,force_bounds=s.force_bounds,delay_steps=2)
        c['reward']='8*negative_xy_squared_error + 2*negative_yaw_squared_error; see source snapshot'
        c['implementation_sha256']={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
            for name in ('sfyg_active_arm_core.py','sfyg_active_arm_env.py','sfyg_teacher_core.py','sfyg_teacher_env.py')}
        if handle:
            from dataclasses import replace
            longitudinal = replace(s, profile='longitudinal')
            parent_contract = deepcopy(c)
            parent_contract.update(contract(term.low_sha, longitudinal))
            parent_contract['environment_settings']['force_bounds'] = longitudinal.force_bounds
            c['handle_x_m'] = handles.HANDLE_X_M
            c['privilege'] = 'Fx,Fy and task Mz / [40,40,5]; lateral moment about base origin; longitudinal force at payload COM'
            c['command_bounds'] = list(handles.COMMAND_BOUNDS)
            c['environment_settings']['force_bounds'] = [8.,8.,2.]
            c = calibration.calibrated_contract(c)
            c['reward'] = c['reward'].replace('2*negative_yaw', '12*negative_yaw')
            c['implementation_sha256']['sfyg_handle_task.py'] = hashlib.sha256(Path(handles.__file__).read_bytes()).hexdigest()
        obs,_=env.reset(seed=args.seed)
        if obs['policy'].shape[-1]!=147 or obs['critic'].shape[-1]!=177: raise ValueError('Observation mismatch')
        mass=term._asset.root_physx_view.get_masses()[:,term.payload_id]
        if not torch.allclose(mass,torch.full_like(mass,.5),atol=1e-5): raise ValueError('Payload mass mismatch')
        write(out/'contract.json',c)
        sources={}
        for name in ('sfyg_active_arm_core.py','sfyg_active_arm_env.py','train_sfyg_active_teacher.py',
                     'sfyg_teacher_core.py','sfyg_teacher_env.py'):
            dest=out/'sources'/name; dest.parent.mkdir(exist_ok=True)
            shutil.copy2(Path(__file__).parent/name,dest)
            sources[name]=hashlib.sha256(dest.read_bytes()).hexdigest()
        rcfg=runner_config(); rcfg['save_interval']=args.save_interval
        experiment=None
        if handle:
            shutil.copy2(handles.__file__,out/'sources'/'sfyg_handle_task.py')
            sources['sfyg_handle_task.py'] = c['implementation_sha256']['sfyg_handle_task.py']
            rcfg['algorithm'].update(schedule='fixed', learning_rate=5e-5)
            experiment = dict(handle_x_m=handles.HANDLE_X_M, parent=str(args.teacher_checkpoint))
            if resume:
                experiment.update(resume=True, target_updates=args.max_iterations)
            if scratch_data:
                import sfyg_scratch_prewarm
                dest = out/'sources'/'sfyg_scratch_prewarm.py'
                shutil.copy2(sfyg_scratch_prewarm.__file__, dest)
                sources[dest.name] = hashlib.sha256(dest.read_bytes()).hexdigest()
                experiment.update(parent=None, initialization='random', prewarm_data=str(scratch_data))
        if args.start_ab:
            rcfg['algorithm']['schedule']='fixed'
            dest=out/'sources'/'sfyg_active_start.py'
            shutil.copy2(Path(__file__).with_name(dest.name),dest)
            sources[dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
            experiment=dict(group=args.start_ab, start_reward=START_CONFIG if args.start_ab=='B' else None,
                            checkpoint_sha256=hashlib.sha256(Path(args.teacher_checkpoint).read_bytes()).hexdigest() if args.teacher_checkpoint else None)
        if args.start_ab=='C':
            import sfyg_active_vx
            dest=out/'sources'/'sfyg_active_vx.py'
            shutil.copy2(sfyg_active_vx.__file__,dest)
            sources[dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
        write(out/'run.json',dict(arguments=vars(args),contract=c,sources=sources,agent=rcfg,experiment=experiment,
                                environment=cfg.to_dict(),source_core=source_core,low_interface=term.low_cfg))
        if args.mode in ('train','smoke'):
            if args.mode=='train':
                if not args.probe_report: raise ValueError('Training requires --probe_report from Isaac probe')
                report=json.loads(Path(args.probe_report).read_text())
                validate_probe(report,c)
            class Runner(OnPolicyRunner):
                def log(self,locs,*a,**kw):
                    self.updates=locs['it']+1
                    super().log(locs,*a,**kw)
                    self.writer.add_scalar('ActiveArm/target_offset_rms',
                        float((term.arm_target-term.nominal[:,:6]).square().mean().sqrt()),locs['it'])
                    self.writer.add_scalar('ActiveArm/tracking_rms',
                        float((term._asset.data.joint_pos[:,term.arm_ids]-term.arm_target).square().mean().sqrt()),locs['it'])
                    if resume and self.updates < args.max_iterations and self.updates % args.save_interval == 0:
                        self.save(out/f'model_{self.updates}.pt')
                def save(self,path,infos=None):
                    if fingerprint(term.low)!=before: raise RuntimeError('Frozen low changed')
                    torch.save(dict(model_state_dict=self.alg.actor_critic.state_dict(),
                        optimizer_state_dict=self.alg.optimizer.state_dict(),iter=getattr(self,'updates',0),
                        sfyg_active_contract=c,start_experiment=experiment,development_only=args.mode=='smoke'),path)
            runner=Runner(RslRlVecEnvWrapper(env,clip_actions=None),deepcopy(rcfg),log_dir=str(out),device=args.device)
            if resume:
                saved = torch.load(args.teacher_checkpoint,map_location=env.device,weights_only=False)
                restore_omni(runner,saved,c,args.max_iterations)
                print(f'[RESUME] {runner.current_learning_iteration} -> {args.max_iterations} updates',flush=True)
            elif (args.start_ab or handle) and args.teacher_checkpoint:
                saved=torch.load(args.teacher_checkpoint,map_location=env.device,weights_only=False)
                if not compatible_active_weights(saved,parent_contract if handle else c):
                    raise ValueError('Fine-tune parent must match the active longitudinal teacher contract')
                if args.start_ab=='C' and (saved.get('iter')!=5000 or saved.get('start_experiment')):
                    raise ValueError('C requires the original 5000-update active teacher')
                runner.alg.actor_critic.load_state_dict(saved['model_state_dict'],strict=True)
                if handle:
                    # These two rows were masked during longitudinal training.
                    with torch.no_grad():
                        head = runner.alg.actor_critic.actor[-1]
                        head.weight[1:3].zero_()
                        head.bias[1:3].zero_()
            else:
                initialize_teacher(runner.alg.actor_critic)
                if scratch_data:
                    stats = sfyg_scratch_prewarm.fit(runner.alg.actor_critic.actor, Path(scratch_data), c)
                    write(out/'prewarm.json', stats)
                    print('[PREWARM]',stats,flush=True)
            low_ids={id(p) for p in term.low.parameters()}
            if any(id(p) in low_ids for group in runner.alg.optimizer.param_groups for p in group['params']):
                raise RuntimeError('Low-level entered optimizer')
            if args.mode=='smoke':
                # Two PPO rollouts alone end before the 3 s settling period.
                # Exercise real active targets/history and a partial reset first.
                with torch.inference_mode():
                    check_start=args.start_ab=='B'
                    observed_penalty=False
                    if check_start:
                        term.wrench[:]=torch.tensor([8.,0.,0.],device=env.device)
                    for _ in range(240 if check_start else 200):
                        action=torch.zeros(env.num_envs,9,device=env.device)
                        action[:,0]=0. if check_start else .2; action[:,3:]=.08
                        obs,_,failed,_,_=env.step(action)
                        if failed.any(): raise RuntimeError('Active smoke rollout failed physically')
                        if check_start and term.detector.assisting.any():
                            observed_penalty |= bool((term.detector.penalty(term.command[:,0],term.interval_reference[:,0])<0).any())
                    if check_start and not observed_penalty:
                        raise RuntimeError('Expected a forward start shortfall in the active-arm smoke rollout')
                    if not (term.arm_target-term.nominal[:,:6]).abs().max()>.01:
                        raise RuntimeError('Arm target remained masked')
                    if not obs['policy'][:,:144].reshape(-1,8,18)[:,:,12:].abs().max()>.01:
                        raise RuntimeError('Executed arm target missing from observation history')
                    if env.num_envs>1:
                        other=term.arm_history.data[1].clone()
                        env._reset_idx(torch.tensor([0],device=env.device))
                        torch.testing.assert_close(term.arm_history.data[1],other)
                        if term.arm_history.data[0].any(): raise RuntimeError('Partial reset leaked history')
                    write(out/'interface_audit.json',dict(active_targets=True,target_history=True,
                          partial_reset=env.num_envs>1,frozen_low=fingerprint(term.low)==before,
                          observed_start_shortfall=observed_penalty if check_start else None))
            if args.start_ab=='C':
                sfyg_active_vx.train(runner,term,env,args,out,experiment)
            else:
                runner.learn(args.max_iterations-runner.current_learning_iteration,init_at_random_ep_len=False)
            if not all(torch.isfinite(p).all() for p in runner.alg.actor_critic.parameters()):
                raise FloatingPointError('Nonfinite trained actor/critic')
            if args.mode=='train': export_teacher(runner.alg.actor_critic,out/'exported'/f'model_{args.max_iterations}',c)
        else:
            actor=None
            gate_mz = False
            if student:
                manifest = json.loads(Path(student).with_name('training.json').read_text())
                if (manifest['contract'] != c or
                        hashlib.sha256(Path(student).read_bytes()).hexdigest() != manifest['jit_sha256']):
                    raise ValueError('Student checkpoint or execution contract mismatch')
                actor = torch.jit.load(student,map_location=env.device).eval()
            elif args.mode=='eval':
                if not args.teacher_checkpoint: raise ValueError('Evaluation requires teacher checkpoint')
                saved=torch.load(args.teacher_checkpoint,map_location=env.device,weights_only=False)
                if not compatible_active_weights(saved,c): raise ValueError('Active teacher contract mismatch/development checkpoint')
                if 'handle_execution' in saved:
                    from sfyg_handle_execution import RULE, apply_rule
                    if (not handle or diagnostic or saved['handle_execution'] != RULE or
                            saved.get('head_training',{}).get('updated_rows') != [1,2]):
                        raise ValueError('Reference-Mz gate requires a tagged two-row omni teacher evaluation')
                    gate_mz = True
                if args.start_ab=='C' and Path(args.teacher_checkpoint).stem != f"model_{saved['iter']}":
                    raise ValueError('Checkpoint filename and actual update count differ')
                actor=ActorCritic(147,177,9,actor_hidden_dims=[128]*3,critic_hidden_dims=[128]*3,activation='elu').to(env.device)
                actor.load_state_dict(saved['model_state_dict']); actor.eval()
                if walk_video or walk_view:
                    if gate_mz:
                        raise ValueError('Walk-turn video expects the native omni teacher')
                    from sfyg_walk_turn_video import record,view
                    if walk_view:
                        view(env,term,actor,args.seed,app,walk_view)
                    else:
                        record(env,term,actor,args.seed,out,app)
                    if fingerprint(term.low)!=before:
                        raise RuntimeError('Frozen policy changed')
                    write(out/'completion.json',dict(completed=True,mode='walk_turn_view' if walk_view else 'walk_turn_video',frozen_weights_verified=True))
                    return
            cases=([(cmd,j) for cmd in c.get('probe_commands',s.probe_commands)
                    for j in (-2,0,1,2,3,4,5,-1)] if actor is None else
                   [(w,-3) for w in ([[fx,0.,0.] for fx in (eval_fx or EVAL_FX)] if args.start_ab else s.evaluation_wrenches)])
            reports=[]
            if handle and actor is not None:
                cases = [(v,-3) for v in ([[0.,0.,0.],[8.,0.,0.],[-8.,0.,0.]] +
                                         [handles.side_case(*case) for case in handles.LATERAL_CASES])]
            if diagnostic == 'center_force_sweep':
                cases = [(handles.side_case('center', sign*fy),-3)
                         for fy in (8.,12.,16.) for sign in (1,-1)]
            elif diagnostic == 'turn_sequences':
                from sfyg_walk_turn_video import lateral_force
                cases = [([fx,fy,handles.HANDLE_X_M*fy],-3) for fx in (8.,-8.) for fy in (8.,-8.)]
            elif diagnostic:
                cases = ([(handles.side_case('front',-8.),-3)] if diagnostic == 'front_right' else
                         [(handles.side_case('center',fy),-3) for fy in handles.SIDE_FORCES])
            if export_labels:
                (out/'student_vx').mkdir()
            shared = {0: [], 8: []} if args.start_ab=='C' and saved.get('iter')==5000 else {}
            with torch.inference_mode(),(out/'steps.jsonl').open('w') as stream:
                for case_index,(vector,joint) in enumerate(cases):
                    for episode in range(args.episodes):
                        obs,_=env.reset(seed=args.seed+episode)
                        term.wrench[:]=torch.tensor(vector if actor is not None else [0.,0.,0.],device=env.device)
                        # Refresh privileged input after overriding the sampled wrench.
                        obs=env.observation_manager.compute()
                        alive=torch.ones(env.num_envs,dtype=torch.bool,device=env.device)
                        rows=[[] for _ in range(env.num_envs)]
                        samples=[]
                        for step in range(1000):
                            if not app.is_running(): raise RuntimeError('Simulator interrupted')
                            if diagnostic == 'turn_sequences':
                                fy = lateral_force(step*.02, 1 if vector[1]>0 else -1)
                                term.wrench[:,1] = fy
                                term.wrench[:,2] = handles.HANDLE_X_M*fy
                                obs['policy'][:,-3:] = term.reference()
                            if student:
                                raw = actor(obs['policy'][:,:144])
                            elif actor is not None:
                                raw = actor.act_inference(obs['policy'])
                            else:
                                raw = probe_action(step*.02,joint,vector,s).to(env.device).repeat(env.num_envs,1)
                            if gate_mz:
                                native = raw
                                raw = apply_rule(native, term.reference())
                                settling = term.time() < term.settings.settle
                            if diagnostic in ('zero_wz','zero_wz_vy70'):
                                raw = raw.clone()
                                raw[:,2] = 0.
                                if diagnostic == 'zero_wz_vy70':
                                    raw[:,1] = .70 * raw[:,1].clamp(-.30,.30)
                            if vector[0] in shared and 250 <= step < 650:
                                shared[vector[0]].append(torch.cat((obs['policy'],raw[:,:1]),1)[alive].cpu())
                            if export_labels:
                                # Same pre-action history as the teacher, excluding privileged wrench.
                                history = obs['policy'][alive, :144].clone()
                            obs,reward,failed,timeout,info=env.step(raw)
                            if gate_mz:
                                state = info['teacher_state']
                                expected = native[:,1:3].clamp(-native.new_tensor(c['command_bounds'][1:]),
                                                               native.new_tensor(c['command_bounds'][1:]))
                                expected[settling] = 0.
                                expected[:,1].masked_fill_(state['applied_wrench'][:,2] == 0, 0.)
                                if not torch.equal(state['command'][alive,1:3],expected[alive]):
                                    raise RuntimeError('Executed vy/wz differs from the specified reference-Mz rule')
                                state['native_raw_wz'] = native[:,2]
                            if export_labels:
                                state = info['teacher_state']
                                command = state['command'][alive, :1]
                                zero_fx = state['applied_wrench'][alive, :1] == 0
                                if torch.any(command[zero_fx] != 0):
                                    raise RuntimeError('Executed teacher vx is nonzero at zero Fx')
                                samples.append((history.cpu(), command.cpu(), alive.nonzero().flatten().cpu(),
                                                torch.full((len(command),),step,dtype=torch.long)))
                            if not torch.isfinite(reward).all() or not all(torch.isfinite(v).all() for v in obs.values()):
                                raise FloatingPointError('Nonfinite rollout')
                            st={k:v.cpu().tolist() for k,v in info['teacher_state'].items()}
                            for i in alive.nonzero().flatten().tolist():
                                row={k:v[i] for k,v in st.items()}
                                if diagnostic == 'front_right' and (failed[i] or timeout[i]):
                                    row['end_reasons'] = env.end_reasons.get(i,[])
                                row.update(environment=i,episode=episode,case=vector,joint=joint,failed=bool(failed[i]),
                                    arm_tracking_error=max(abs(q-t) for q,t in zip(row['arm_q'],row['arm_target'])),
                                    arm_excursion=max(abs(v) for v in row['arm_error']))
                                stream.write(json.dumps(row,allow_nan=False)+'\n'); rows[i].append(row)
                            alive &= ~(failed|timeout)
                            if not alive.any(): break
                        if export_labels:
                            h,v,ids,steps = (torch.cat(col) for col in zip(*samples))
                            torch.save(dict(history144=h, executed_vx=v, env=ids, step=steps,
                                            seed=args.seed+episode, wrench_case=vector),
                                       out/'student_vx'/f'case_{case_index}_episode_{episode}.pt')
                        for i,data in enumerate(rows):
                            metrics = (calibration.score(data, vector, joint) if handle and actor is None
                                       else summarize(data,joint not in (-2,-3)))
                            result=dict(environment=i,episode=episode,case=vector,joint=joint,**metrics)
                            if diagnostic == 'center_force_sweep':
                                # Allow one control interval for post-step timestamp alignment.
                                loaded = [r['applied_wrench'] for r in data if 5.02 < r['time_s'] < 13]
                                if any(abs(w[1]-vector[1]) > 1e-4 or w[0] or w[2] for w in loaded):
                                    raise ValueError(f'Unexpected task wrench for center pull {vector}')
                            if actor is not None:
                                plateau=[r for r in data if 5<=r['time_s']<13]
                                result['force_tracking_rmse']=[sum((r['velocity'][a]-r['reference'][a])**2 for r in plateau)/max(1,len(plateau)) for a in range(3)]
                                result['force_tracking_rmse']=[v**.5 for v in result['force_tracking_rmse']]
                                result['passed']=result['passed'] and all(v<b for v,b in zip(result['force_tracking_rmse'],[.075,.075,.15]))
                                if handle and result['completed']:
                                    result['motion'] = handles.motion(data)
                                    if vector[1]:
                                        vy, wz = result['motion']['vy'], result['motion']['wz']
                                        sign = 1 if vector[1] > 0 else -1
                                        result['lateral_progress'] = sign*vy > .10
                                        result['yaw_response'] = sign*wz > .30 if vector[2] else abs(wz) < .05
                                        cmd_wz = result['motion']['cmd_wz']
                                        result['yaw_command'] = sign*cmd_wz > .30 if vector[2] else abs(cmd_wz) < .05
                                        result['passed'] &= all(result[k] for k in ('lateral_progress','yaw_response','yaw_command'))
                                if s.profile == 'longitudinal' or (handle and vector[1] == 0):
                                    result.update(longitudinal_tracking(data, vector[0]))
                                    if args.start_ab or handle:
                                        result.update(start_metrics(data,vector[0]))
                                    if args.start_ab=='C':
                                        result.update(sfyg_active_vx.overshoot(data,vector[0]))
                                    result['passed'] = result['passed'] and result['force_progress']
                            reports.append(result); print('[ACTIVE]',result,flush=True)
            if shared:
                torch.save({fx:torch.cat(samples) for fx,samples in shared.items() if samples},
                           out/'shared_inputs.pt')
            report=dict(contract=c,simulator='isaac',mode=args.mode,reports=reports,
                        passed=all(r['passed'] for r in reports),frozen_weights_verified=fingerprint(term.low)==before,
                        hardware_acceptance=False)
            if gate_mz:
                report.update(handle_execution=RULE, execution_parent_sha256=saved['execution_parent_sha256'],
                              executed_vy_wz_verified=True)
            if student:
                report.update(controller='student_history144',teacher_vx_gate=False)
            write(out/'evaluation.json',report)
            if diagnostic == 'center_force_sweep':
                for label,seed in (('All',None),('Seed 144',144)):
                    print(label,'Fy complete moving cmd_vy vy wz yaw_deg')
                    for vector,_ in cases:
                        group = [r for r in reports if r['case']==vector and
                                 (seed is None or args.seed+r['episode']==seed)]
                        good = [r for r in group if r['completed']]
                        moved = sum(r['lateral_progress'] for r in good)
                        values = [mean(r['motion'][k] for r in good) for k in ('cmd_vy','vy','wz','yaw_deg')] if good else []
                        print(f'{vector[1]:+g} N', f'{len(good)}/{len(group)}', f'{moved}/{len(group)}',
                              *(f'{v:+.4f}' for v in values))
            if handle and actor is not None and not diagnostic:
                pairs = handles.paired_report(reports,args.seed)
                write(out/'paired.json',pairs)
                for fy in handles.SIDE_FORCES:
                    group = [p for p in pairs if p['fy']==fy]
                    valid = [p for p in group if p['front_minus_center'] is not None]
                    print(f'Fy={fy:+g} N complete pairs {len(valid)}/{len(group)}')
                    for side in ('center','front','front_minus_center'):
                        if valid:
                            print(side, {k:round(sum(p[side][k] for p in valid)/len(valid),5)
                                         for k in ('cmd_vy','vy','cmd_wz','wz','yaw_deg')})
        if fingerprint(term.low)!=before: raise RuntimeError('Frozen policy changed')
        verify_source(ROOT)
        write(out/'completion.json',dict(completed=True,mode=args.mode,frozen_weights_verified=True,source_core_verified=True))
        if args.mode=='probe' and not report['passed']: raise RuntimeError('Adaptation probe failed; inspect per-case results before training')
    finally:
        if runner is not None and runner.writer is not None: runner.writer.close()
        env.close()

if __name__=='__main__':
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['probe','train','eval','smoke'],default='probe')
    p.add_argument('--profile',choices=['omni','longitudinal'],default='omni')
    p.add_argument('--handle_omni', action='store_true', help='Center and virtual front-handle pulling curriculum')
    p.add_argument('--walk_turn_video',action='store_true',help='Record forward, front-handle diagonal pull, forward and release')
    p.add_argument('--walk_turn_view',nargs='?',const='forward',choices=['forward','backward'],
                   help='Watch left/right turns while walking forward or backward in the Isaac Sim viewport')
    p.add_argument('--scratch_prewarm', metavar='EVAL_DIR',
                   help='Random upper policy; initialize three velocity rows from recorded histories and calibrated references')
    p.add_argument('--handle_diagnostic', choices=['zero_wz','zero_wz_vy70','front_right','center_force_sweep','turn_sequences'])
    p.add_argument('--low_checkpoint',required=True)
    p.add_argument('--teacher_checkpoint')
    p.add_argument('--resume_omni',action='store_true',help='Restore full handle PPO checkpoint; max_iterations is cumulative')
    p.add_argument('--student_jit',help='Evaluate the full history144 student without privileged velocity gates')
    p.add_argument('--start_ab', choices=['A','B','C'],help='Active longitudinal teacher fine-tune / extended evaluation')
    p.add_argument('--probe_report')
    p.add_argument('--num_envs',type=int,default=4)
    p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--eval_fx',type=float,nargs='+',help='Ordered longitudinal evaluation force cases in N')
    p.add_argument('--export_student_vx',action='store_true',help='Save pre-action arm history and executed vx labels')
    p.add_argument('--amplitude',type=float,default=.15)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max_iterations',type=int,default=5000)
    p.add_argument('--save_interval',type=int,default=250)
    p.add_argument('--output_dir',required=True)
    AppLauncher.add_app_launcher_args(p)
    args=p.parse_args()
    if args.walk_turn_video:
        args.enable_cameras=True
    launcher=AppLauncher(args); status=0
    try: main(args,launcher.app)
    except BaseException:
        traceback.print_exc(); status=1
    finally:
        launcher.app.app.post_quit(status); launcher.app.close()
    raise SystemExit(status)
