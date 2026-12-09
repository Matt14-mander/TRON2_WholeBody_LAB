"""Two free robots carrying a beam. Leader backs away, follower sees only grip reaction and arm history."""
import argparse
import csv
from datetime import datetime
from contextlib import nullcontext
import sys
import time
import torch
import numpy as np
import mujoco
from run_sfyg_cooperate import ROOT, load_bundle, CooperativeScene, grasp_reaction

sys.path.insert(0, str(ROOT/'scripts/rsl_rl'))
from sfyg_active_arm_core import ActiveSettings, ROBUST_POLICY_SHA, execute
from sfyg_handle_task import WRENCH_SCALE

ARM = slice(10,16)
DEFAULT = ROOT/'logs/rsl_rl/sfyg_omni_scratch_2048_7aZg8ht6/train/model_8000.pt'


def load(args):
    cfg, low = load_bundle(ROOT/'logs/hardware_bundles/sfyg_robust5000')
    saved = torch.load(args.teacher, map_location='cpu', weights_only=False)
    c = saved['sfyg_active_contract']
    settings = ActiveSettings(**c['settings']).validate()
    if (cfg['policy_sha256'] != ROBUST_POLICY_SHA or c['low_policy_sha256'] != cfg['checkpoint_sha256']
            or settings.profile != 'omni' or not np.isclose(settings.dt,cfg['physics_dt']*cfg['decimation'])):
        raise ValueError('Teacher/bundle mismatch')
    nn = torch.nn
    actor = nn.Sequential(nn.Linear(147,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),
                          nn.Linear(128,128),nn.ELU(),nn.Linear(128,9))
    actor.load_state_dict({k[6:]:v for k,v in saved['model_state_dict'].items() if k.startswith('actor.')})
    print('Teacher',args.teacher,'bounds',c['command_bounds'])
    return cfg, low, actor.eval(), settings, c['command_bounds']


def drive(robot, low, cmd):
    obs, hist = robot.observation()
    robot.set_action(low(torch.from_numpy(obs[None]),torch.from_numpy(hist[None]),cmd[None])[0].numpy())


def spring_step(scene, k, damping):
    """Apply equal/opposite world forces at each pair of moving sites."""
    m,d = scene.model,scene.data
    d.qfrc_applied.fill(0)
    mujoco.mj_step1(m,d)
    u,v = np.empty(6),np.empty(6)
    for r in scene.robots:
        hand = m.eq_obj1id[r.eq]
        p,h = d.site_xpos[hand],d.site_xpos[r.site]
        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_SITE,hand,u,0)
        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_SITE,r.site,v,0)
        force = k*(h-p)+damping*(v[3:]-u[3:])
        torque = np.zeros(3)
        mujoco.mj_applyFT(m,d,force,torque,p,m.site_bodyid[hand],d.qfrc_applied)
        mujoco.mj_applyFT(m,d,-force,torque,h,scene.payload,d.qfrc_applied)
        if r is scene.robots[1]:
            follower_force = force
    mujoco.mj_step2(m,d)
    return np.r_[follower_force,0.,0.,0.]


def measure(scene, r, w=None):
    d = scene.data
    if w is None:
        w = grasp_reaction(scene.model,d,r.eq,scene.payload)
    rot = d.xmat[r.base].reshape(3,3)
    f = rot.T @ w[:3]
    offset = rot.T @ (d.site_xpos[scene.model.eq_obj1id[r.eq]]-d.xpos[r.base])
    mz = (rot.T @ w[3:] + np.cross(offset,f))[2]
    return np.r_[f,mz]


def state(r):
    v,w,g = r.base_state()
    R = r.data.xmat[r.base].reshape(3,3)
    return [*r.data.xpos[r.base,:2], np.arctan2(R[1,0],R[0,0]), *v[:2], w[2],
            np.degrees(np.arccos(np.clip(-g[2],-1,1)))]


def trial(scene, case, args, policy, view, out):
    cfg,low,actor,s,bounds = policy
    scene.reset()
    a,b = scene.robots
    d = scene.data
    if args.spring:
        for r in scene.robots:
            d.eq_active[r.eq] = False
        d.qacc_warmstart.fill(0)
        mujoco.mj_forward(scene.model,d)
    k = np.array([args.kxy,args.kxy,args.kz])
    damping = np.array([args.dxy,args.dxy,args.dz])
    alpha = 1-np.exp(-s.dt/args.tau) if args.tau else 1.
    nom = torch.tensor(b.defaults[ARM],dtype=torch.float32)
    target = nom.clone()
    hard = torch.tensor(scene.model.jnt_range[b.joints[ARM]],dtype=torch.float32)
    limits = hard.mean(1,keepdim=True)*.05 + hard*.95
    history = torch.zeros(8,18)
    signal = np.zeros(3)
    trace = []
    forces = []
    end = 14 + args.cruise
    for i in range(round((end+4)/s.dt)):
        start = time.monotonic()
        t = i*s.dt
        ramp = np.clip(min(t-3,end-t),0,1)
        turn = np.clip(min(t-7,11-t)*2,0,1)
        lead = torch.tensor([-args.speed*ramp*(case!='idle'),0.,args.yaw*turn*
                             {'left':1,'right':-1}.get(case,0)],dtype=torch.float32)
        q = torch.tensor(d.qpos[b.qpos[ARM]],dtype=torch.float32)
        dq = torch.tensor(d.qvel[b.qvel[ARM]],dtype=torch.float32)
        history = history.roll(-1,0)
        if i:
            history[-1] = torch.cat((q-nom,dq,target-nom))
        raw = actor(torch.cat((history.flatten(),torch.tensor(signal/WRENCH_SCALE,dtype=torch.float32))))
        cmd,target = execute(raw,target,nom,limits,s,bounds)
        if t < 3:
            cmd.zero_()
            target = nom.clone()
        if signal[0] == 0:
            cmd[0] = 0.
        if args.hold_arm or args.base_grips:
            target = nom.clone()
        drive(a,low,lead)
        drive(b,low,cmd)
        b.target[ARM] = target.numpy()
        samples = []
        # Keep the 200 Hz delay queues independent of the solver step. Read
        # each constraint solve before the next substep replaces its reaction.
        for _ in range(cfg['decimation']):
            for robot in scene.robots:
                robot.write_controls()
            for _sub in range(args.substeps):
                if args.spring:
                    w = measure(scene,b,spring_step(scene,k,damping))
                else:
                    mujoco.mj_step(scene.model,d)
                    w = measure(scene,b)
                samples.append(w)
                forces.append([d.time,*w,np.linalg.norm(w[:2]),np.linalg.norm(w[:3]),*scene.grasp_errors(),
                               np.max(np.abs(d.qvel[b.qvel[ARM]]))])
        a.control_steps += 1
        b.control_steps += 1
        sa,sb = state(a),state(b)
        trace.append([d.time,*lead.tolist(),*signal,*cmd.tolist(),*sa,*sb,np.linalg.norm(np.subtract(sa[:2],sb[:2]))])
        fx,fy,_,mz = np.mean(samples,axis=0)
        # Proxy for training's exogenous wrench. Never use leader commands
        # or the case label to induce follower motion.
        measured = np.array([fx,fy,mz])
        signal = signal + alpha*(measured-signal) if args.tau else measured
        if view:
            if not view.is_running():
                return False
            with view.lock():
                view.cam.lookat[:] = (d.xpos[a.base]+d.xpos[b.base])/2
                if i==0:
                    view.cam.distance,view.cam.elevation,view.cam.azimuth=4.2,-23,108
            view.sync()
            time.sleep(max(0,s.dt-(time.monotonic()-start)))
        if max(sa[-1],sb[-1]) > 40:
            print('Tilt stop',case,d.time,sa[-1],sb[-1])
            break
    keys = ['t','lead_cmd_vx','lead_cmd_vy','lead_cmd_wz','input_fx','input_fy','input_mz','cmd_vx','cmd_vy','cmd_wz']
    keys += [p+'_'+k for p in ('leader','follower') for k in ('x','y','yaw','vx','vy','wz','tilt_deg')]+['distance']
    for suffix,cols,rows in [('steps',keys,trace),('force','t fx fy fz mz horizontal total leader_gap follower_gap arm_speed_max'.split(),forces)]:
        with (out/f'{case}_{suffix}.csv').open('w',newline='') as fp:
            writer = csv.writer(fp)
            writer.writerow(cols)
            writer.writerows(rows)
    z = np.array(trace)
    f = np.array(forces)
    for col in [12,19]:
        z[:,col] = np.degrees(np.unwrap(z[:,col]))
    for phase,lo,hi in [('settle',0,3),('forward',3,7),('middle',7,11),('exit',11,end),('stop',end,end+4)]:
        x = z[(z[:,0]>lo+1e-7)&(z[:,0]<=hi+1e-7)]
        y = f[(f[:,0]>lo+1e-7)&(f[:,0]<=hi+1e-7)]
        if not len(x): continue
        peak = y[np.argmax(y[:,6])]
        print(case,phase,round(x[-1,0],2),'dxL/F yawL/F gapEnd xy95 total95 peak peakTime >200%',
              np.round([*(x[-1,[10,17,12,19]]-x[0,[10,17,12,19]]),x[-1,-1],
                        *np.percentile(y[:,5:7],95,axis=0),peak[6],peak[0],100*np.mean(y[:,6]>200)],3))
    return True


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher',default=DEFAULT)
    p.add_argument('--cases',nargs='+',choices=['idle','straight','left','right'],default=['idle','straight','left','right'])
    p.add_argument('--gui',action='store_true')
    p.add_argument('--speed',type=float,default=.2)
    p.add_argument('--yaw',type=float,default=.35)
    p.add_argument('--mass',type=float,default=1.)
    p.add_argument('--spring',action='store_true')
    p.add_argument('--kxy',type=float,default=200.)
    p.add_argument('--kz',type=float,default=800.)
    p.add_argument('--dxy',type=float,default=20.)
    p.add_argument('--dz',type=float,default=40.)
    p.add_argument('--tau',type=float,default=0.,help='Teacher wrench low-pass time constant in seconds')
    p.add_argument('--hold-arm',action='store_true')
    p.add_argument('--base-grips',action='store_true',help='Ball joints on virtual rigid arms, hold physical arm targets nominal')
    p.add_argument('--substeps',type=int,choices=[1,2,4,8],default=8)
    p.add_argument('--cruise',type=float,default=0.,help='Extra straight seconds after the turn')
    p.add_argument('--soft',action='store_true',help='Change physical grip impedance, no force clipping')
    p.add_argument('--spacing',type=float,default=2.)
    p.add_argument('--grip',choices=['ball','weld'],default='ball')
    args = p.parse_args()
    if args.spring and (args.soft or args.base_grips or args.grip!='ball'):
        p.error('Spring replaces both ball constraints and requires hand sites')
    params = [args.kxy,args.kz,args.dxy,args.dz,args.tau]
    if not np.isfinite(params).all() or min(params)<0:
        p.error('Invalid spring or filter settings')
    if not np.isfinite([args.speed,args.yaw,args.cruise]).all() or min(args.speed,args.yaw,args.cruise)<0:
        p.error('Use finite nonnegative speed, yaw and cruise duration')
    torch.set_num_threads(1)
    policy = load(args)
    scene = CooperativeScene([policy[0]]*2,spacing=args.spacing,payload_mass=args.mass,delay_steps=2,
                             seed=144,grasp_model=args.grip,layout='leader-follow',facing=True,physics_substeps=args.substeps,
                             base_grips=args.base_grips)
    if args.soft:
        for r in scene.robots:
            scene.model.eq_solimp[r.eq,:2] = .7
            scene.model.eq_solref[r.eq,:2] = [.06,1.]
    out = ROOT/'logs/mujoco'/datetime.now().strftime('pair_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out)
    (out/'args.txt').write_text(str(args),encoding='utf8')
    ctx = nullcontext()
    if args.gui:
        import mujoco.viewer as viewer
        ctx = viewer.launch_passive(scene.model,scene.data)
    with ctx as view:
        for case in args.cases:
            if not trial(scene,case,args,policy,view,out): break
    from summarize_sfyg_pair import summarize
    summarize(out)
    print('Results',out)


if __name__ == '__main__':
    main()
