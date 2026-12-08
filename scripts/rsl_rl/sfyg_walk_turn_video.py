"""One-env visual check of forward walking through a signed front-handle turn."""
import csv
import math
import time

import numpy as np
import torch

from sfyg_handle_task import HANDLE_X_M
from train_sfyg_teacher import warm_camera


def lateral_force(t, sign):
    return sign * 8. * max(0., min(1., (t-6.)/.5, (10.-t)/.5))


def step_turn(env,term,actor,obs,t,sign,fx=8.):
    fy = lateral_force(t,sign)
    term.wrench[:] = term.wrench.new_tensor([fx,fy,HANDLE_X_M*fy])
    obs['policy'][:,-3:] = term.reference()
    return env.step(actor.act_inference(obs['policy']))


@torch.inference_mode()
def view(env,term,actor,seed,app,travel):
    fx = -8. if travel == 'backward' else 8.
    for direction,sign in (('left',1),('right',-1)):
        obs,_ = env.reset(seed=seed)
        print(f'Live: {travel}, {direction} turn, seed {seed}',flush=True)
        turning = []
        for step in range(1000):
            if not app.is_running():
                raise RuntimeError('Viewer closed before the demo finished')
            start = time.monotonic()
            obs,_,failed,timeout,info = step_turn(env,term,actor,obs,step*.02,sign,fx)
            velocity = info['teacher_state']['velocity'][0]
            if 325 <= step < 475:
                turning.append(velocity.clone())
            if step%50 == 0:
                vx,vy,wz = info['teacher_state']['velocity'][0].tolist()
                print(f'{direction} t={step*.02:.0f}s vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f}',flush=True)
            if failed[0] or timeout[0]:
                break
            time.sleep(max(0.,start+.02-time.monotonic()))
        if turning:
            v = torch.stack(turning)
            vx,vy,wz = v.mean(0).tolist()
            both = ((v[:,0]*fx > 0) & (v[:,2]*sign > 0)).sum().item()
            print(f'{travel} {direction} plateau: frames={len(v)}/150 '
                  f'vx={vx:+.3f} vy={vy:+.3f} wz={wz:+.3f} '
                  f'simultaneous requested signs={both}/{len(v)}',flush=True)
        print(f'{travel} {direction}: steps={step+1}/1000 failed={bool(failed[0])}',flush=True)


@torch.inference_mode()
def record(env, term, actor, seed, out, app):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    for direction, sign in (('left',1),('right',-1)):
        obs,_ = env.reset(seed=seed)
        warm_camera(env)
        start_pos = term._asset.data.root_pos_w[0,:2].tolist()
        w,x,y,z = term._asset.data.root_quat_w[0].tolist()
        last_heading = math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        turn = 0.
        path = []
        with imageio.get_writer(str(out/f'{direction}.mp4'),fps=25,codec='libx264') as video, (out/f'{direction}.csv').open('w',newline='') as stream:
            log = csv.writer(stream)
            log.writerow('time phase fx fy mz cmd_vx cmd_vy cmd_wz vx vy wz x y yaw_deg failed'.split())
            for step in range(1000):
                if not app.is_running():
                    raise RuntimeError('Simulator interrupted')
                t = step*.02
                obs,_,failed,timeout,info = step_turn(env,term,actor,obs,t,sign)
                s = info['teacher_state']
                wrench,cmd,vel = (s[k][0].tolist() for k in ('applied_wrench','command','velocity'))
                px,py = s['position'][0,:2].tolist()
                px,py = px-start_pos[0],py-start_pos[1]
                heading = float(s['heading_rad'][0])
                turn += math.degrees(math.atan2(math.sin(heading-last_heading),math.cos(heading-last_heading)))
                last_heading = heading
                phase = ('settle' if t<3 else 'forward' if t<6 else direction+' turn' if t<10
                         else 'forward again' if t<13 else 'unload' if t<15 else 'released')
                log.writerow([t+.02,phase,*wrench,*cmd,*vel,px,py,turn,bool(failed[0])])
                if step%2==0:
                    frame = Image.fromarray(env.render(recompute=True)).convert('RGB')
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0,0,430,60),fill='black')
                    draw.text((8,4),f'{t:.2f}s   {phase}   Fx {wrench[0]:+.1f}   Fy {wrench[1]:+.1f} N',fill='white')
                    draw.text((8,22),f'actual vx {vel[0]:+.2f}   vy {vel[1]:+.2f} m/s   wz {vel[2]:+.2f} rad/s',fill='white')
                    draw.text((8,41),f'heading change {turn:+.1f} deg',fill='white')
                    path.append((px,py))
                    ox,oy = frame.width-108,108
                    scale = 85/max(1.,max(max(abs(a),abs(b)) for a,b in path))
                    trail = [(ox+a*scale,oy-b*scale) for a,b in path]
                    draw.rectangle((ox-98,oy-98,ox+98,oy+98),fill='#172331')
                    if len(trail)>1:
                        draw.line(trail,fill='cyan',width=3)
                    u,v = trail[-1]
                    draw.line((u,v,u+13*math.cos(heading),v-13*math.sin(heading)),fill='yellow',width=3)
                    video.append_data(np.asarray(frame))
                if failed[0] or timeout[0]:
                    break
        print(f'{direction}: {step+1}/1000 steps, failed={bool(failed[0])}, turn={turn:+.1f} deg; {out}/{direction}.mp4',flush=True)
