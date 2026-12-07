"""Bounded active-arm teacher; inherits physical carry asset, never edits SFYG."""
import torch
import json
from pathlib import Path
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from isaaclab.managers import RewardTermCfg, ActionTerm
from sfyg_teacher_env import TeacherAction, TeacherActionCfg, TeacherEnvCfg, TeacherEnv, controller
from sfyg_teacher_core import low_observation, envelope, Settings, History
from sfyg_active_arm_core import ActiveSettings, execute, ROBUST_POLICY_SHA


class ActiveAction(TeacherAction):
    wrench_scale = (40., 40., 10.)
    command_bounds = None
    def __init__(self,cfg,env):
        if not Path(cfg.low_path).is_dir():
            super().__init__(cfg,env)
        else:
            # Also accept the exact official export, for local validation without
            # manufacturing a replacement training checkpoint.
            from sfyg_policy import sha256
            ActionTerm.__init__(self,cfg,env)
            bundle=Path(cfg.low_path)
            self.low_cfg=json.loads((bundle/'deployment.json').read_text())
            if (self.low_cfg['phase']!='robust' or self.low_cfg['policy_sha256']!=ROBUST_POLICY_SHA
                    or sha256(bundle/'policy.pt')!=ROBUST_POLICY_SHA):
                raise ValueError('Invalid robust export')
            with (bundle/'policy.pt').open('rb') as stream:
                self.low=torch.jit.load(stream,map_location=self.device).eval()
            for parameter in self.low.parameters(): parameter.requires_grad_(False)
            self.low_sha=self.low_cfg['checkpoint_sha256']
            self.settings=Settings(**env.cfg.teacher_settings).validate()
            self.leg_ids,names=self._asset.find_joints(self.low_cfg['leg_names'],preserve_order=True)
            if names!=self.low_cfg['leg_names']: raise ValueError('Leg ordering mismatch')
            self.hold_ids,_=self._asset.find_joints(self.low_cfg['names'][10:],preserve_order=True)
            self.arm_ids=self.hold_ids[:6]
            self.body_ids=[self._asset.find_bodies(n)[0][0] for n in ('gripper_base_Link','paint_payload_Link')]
            self.payload_id=self.body_ids[1]
            defaults=self._asset.data.default_joint_pos[:,self.leg_ids+self.hold_ids]
            torch.testing.assert_close(defaults,defaults.new_tensor(self.low_cfg['defaults']).expand_as(defaults))
            self.nominal=defaults[:,10:].clone()
            self.raw=torch.zeros(self.num_envs,9,device=self.device); self.previous=torch.zeros_like(self.raw)
            self.command=torch.zeros(self.num_envs,3,device=self.device)
            self.last_leg=torch.zeros(self.num_envs,10,device=self.device); self.leg_target=defaults[:,:10].clone()
            self.low_history=History(self.num_envs,10,42,self.device,repeat_first=True)
            self.arm_history=History(self.num_envs,8,18,self.device)
            self.target_force=torch.zeros(self.num_envs,device=self.device)
            self.interval_reference=torch.zeros_like(self.command)
            self.world_force=torch.zeros(self.num_envs,1,3,device=self.device)
            self.local_force=torch.zeros_like(self.world_force); self.zero_torque=torch.zeros_like(self.world_force)
            self.low_calls=0
        self.active = ActiveSettings(**env.cfg.active_settings).validate()
        self.arm_target = self.nominal[:,:6].clone()
        self.last_arm_target = self.arm_target.clone()
        self.wrench = torch.zeros_like(self.command)
        self.limits = self._asset.data.soft_joint_pos_limits[:,self.arm_ids]

    @property
    def processed_actions(self): return torch.cat((self.command,self.arm_target),-1)

    def reference(self):
        return self.wrench*envelope(self.time(),self.settings)[:,None]/self.command.new_tensor(self.wrench_scale)

    @torch.no_grad()
    def process_actions(self,actions):
        self.previous.copy_(self.raw); self.raw.copy_(actions)
        self.last_arm_target.copy_(self.arm_target)
        cmd,target = execute(actions,self.arm_target,self.nominal[:,:6],self.limits,self.active,self.command_bounds)
        self.interval_reference.copy_(self.reference())
        if self.cfg.gate_teacher_vx:
            cmd[:, 0].masked_fill_(self.interval_reference[:, 0] == 0, 0.)
        settling = self.time()<self.settings.settle
        cmd[settling]=0
        target[settling]=self.nominal[settling,:6]
        self.command.copy_(cmd); self.arm_target.copy_(target)
        d=self._asset.data
        obs=low_observation(d.root_ang_vel_b,d.projected_gravity_b,d.joint_pos[:,self.leg_ids],
            d.joint_vel[:,self.leg_ids],self.last_leg,self._env.episode_length_buf,self.low_cfg)
        history=self.low_history.append(obs,self._env.common_step_counter)
        output=self.low(obs,history,self.command)
        if not torch.isfinite(output).all(): raise FloatingPointError('Nonfinite LL')
        self.last_leg.copy_(output)
        self.leg_target.copy_(d.default_joint_pos[:,self.leg_ids]+.25*output)
        self.low_calls+=1

    def apply_actions(self):
        held=self.nominal.clone(); held[:,:6]=self.arm_target
        self._asset.set_joint_position_target(self.leg_target,joint_ids=self.leg_ids)
        self._asset.set_joint_position_target(held,joint_ids=self.hold_ids)
        self._asset.set_joint_velocity_target(torch.zeros_like(held),joint_ids=self.hold_ids)
        self._asset.set_joint_effort_target(torch.zeros_like(held),joint_ids=self.hold_ids)
        w=self.interval_reference*self.command.new_tensor(self.wrench_scale)
        force=torch.zeros_like(w); force[:,:2]=w[:,:2]
        torque=torch.zeros_like(w); torque[:,2]=w[:,2]
        base=self._asset.data.root_quat_w
        payload=self._asset.data.body_quat_w[:,self.payload_id]
        self.world_force[:,0]=quat_apply(base,force)
        self.local_force[:,0]=quat_apply_inverse(payload,self.world_force[:,0])
        self.zero_torque[:,0]=quat_apply_inverse(payload,quat_apply(base,torque))
        self._asset.set_external_force_and_torque(self.local_force,self.zero_torque,body_ids=[self.payload_id],is_global=False)

    def reset(self,env_ids=None):
        super().reset(env_ids)
        if not hasattr(self,'arm_target'): return
        ids=slice(None) if env_ids is None else env_ids
        self.arm_target[ids]=self.nominal[ids,:6]
        self.last_arm_target[ids]=self.arm_target[ids]
        n=self.arm_target[ids].shape[0]
        self.wrench[ids]=(torch.rand(n,3,device=self.device)*2-1)*self.command.new_tensor(self.active.force_bounds)
        zero=torch.rand(n,device=self.device)<.2
        self.wrench[ids]=torch.where(zero[:,None],0.,self.wrench[ids])
        self.zero_torque[ids]=0

    def history(self):
        d=self._asset.data
        frame=torch.cat((d.joint_pos[:,self.arm_ids]-self.nominal[:,:6],d.joint_vel[:,self.arm_ids],
                         self.arm_target-self.nominal[:,:6]),-1)
        return self.arm_history.append(frame,self._env.common_step_counter,
                                      valid=self._env.episode_length_buf>0).flatten(1)

    def costs(self):
        d=self._asset.data
        error=self.actual()-self.interval_reference
        return dict(linear_tracking=-error[:,:2].square().sum(-1),
            yaw_tracking=-error[:,2].square(),base_tilt=-d.projected_gravity_b[:,:2].square().sum(-1),
            arm_posture=-(d.joint_pos[:,self.arm_ids]-self.nominal[:,:6]).square().sum(-1),
            arm_velocity=-d.joint_vel[:,self.arm_ids].square().sum(-1),
            target_rate=-((self.arm_target-self.last_arm_target)/self.active.dt).square().sum(-1),
            action_rate=-(self.raw-self.previous).square().sum(-1),
            raw_magnitude=-self.raw.square().sum(-1))

def cost(env,name): return controller(env).costs()[name]

@configclass
class ActiveActionCfg(TeacherActionCfg):
    class_type: type = ActiveAction
    gate_teacher_vx: bool = True

@configclass
class ActiveActions:
    transport=ActiveActionCfg()

@configclass
class ActiveRewards:
    linear_tracking=RewardTermCfg(func=cost,weight=8.,params={'name':'linear_tracking'})
    yaw_tracking=RewardTermCfg(func=cost,weight=2.,params={'name':'yaw_tracking'})
    base_tilt=RewardTermCfg(func=cost,weight=.5,params={'name':'base_tilt'})
    arm_posture=RewardTermCfg(func=cost,weight=.02,params={'name':'arm_posture'})
    arm_velocity=RewardTermCfg(func=cost,weight=.001,params={'name':'arm_velocity'})
    target_rate=RewardTermCfg(func=cost,weight=.001,params={'name':'target_rate'})
    action_rate=RewardTermCfg(func=cost,weight=.002,params={'name':'action_rate'})
    raw_magnitude=RewardTermCfg(func=cost,weight=.0002,params={'name':'raw_magnitude'})
    from sfyg_teacher_env import failure
    failure=RewardTermCfg(func=failure,weight=-2500.)

@configclass
class ActiveEnvCfg(TeacherEnvCfg):
    active_settings: dict = {}
    def __post_init__(self):
        super().__post_init__()
        self.actions=ActiveActions(); self.rewards=ActiveRewards()
        self.episode_length_s=20.

class ActiveEnv(TeacherEnv):
    def state(self):
        state=super().state()
        t=controller(self); d=t._asset.data
        state.update(arm_q=d.joint_pos[:,t.arm_ids].clone(),arm_dq=d.joint_vel[:,t.arm_ids].clone(),
                     arm_target=t.arm_target.clone(),applied_wrench=t.interval_reference*t.command.new_tensor(t.wrench_scale))
        state['force_base']=state['applied_wrench'].clone(); state['force_base'][:,2]=0
        state['torque_base']=torch.zeros_like(state['force_base'])
        state['torque_base'][:,2]=state['applied_wrench'][:,2]
        return state
