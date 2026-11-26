"""Fixed-base, feet-clear fixture test of preparation, never policy inference."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'hardware'))
import sfyg_supported_prepare as prepare
from sfyg_supported_prepare import SupportedPrepare, RECORDED, RECORDED_20261125, configuration
from sfyg_bridge import build_xml, numbers


def preview_input(path, steps, cfg):
    preview = json.loads(path.read_text(encoding='utf-8'))
    origin = prepare.vec(preview['measured_start_rad'], 10)
    target = prepare.vec(preview['prepare_target'], 10)
    if not np.allclose(target, cfg['defaults'][:10], rtol=0, atol=1e-8):
        raise ValueError('Preview target differs from the bundle leg defaults')
    if preview['motor_output'] is not False or preview['policy_calls'] != 0:
        raise ValueError('Expected a read-only suspended preview')
    tilt = float(preview['tilt_deg'])
    speed = float(preview['max_joint_speed_rad_s'])
    if not (0 <= tilt < 12 and 0 <= speed <= .1):
        raise ValueError('Measured tilt or joint speed exceeds suspended start conditions')
    if steps is None:
        return origin, np.array([1., 0., 0., 0.])
    last = None
    with steps.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                last = line
    if last is None:
        raise ValueError('Empty preview steps file')
    row = json.loads(last)
    gravity = prepare.vec(row['gravity'], 3)
    if (row['state'] != 'WAIT' or row['motor_output'] is not False
            or not np.allclose(prepare.vec(row['q'], 10), origin, rtol=0, atol=1e-8)
            or not np.isclose(max(abs(prepare.vec(row['dq'], 10))), speed, rtol=0, atol=1e-8)
            or not .99 <= np.linalg.norm(gravity) <= 1.01
            or not np.isclose(prepare.tilt_degrees(gravity), tilt, rtol=0, atol=1e-5)):
        raise ValueError('Last steps record does not match the supplied preview')
    # Rotation taking body-frame gravity to world down; heading is arbitrary.
    down = np.array([0., 0., -1.])
    gravity = gravity / np.linalg.norm(gravity)
    quat = np.r_[1. + gravity @ down, np.cross(gravity, down)]
    return origin, quat / np.linalg.norm(quat)


def case(cfg, mass, delay, stop_at, out, origin=RECORDED, fixture_quat=(1., 0., 0., 0.)):
    xml, assets, _, _ = build_xml(cfg, mass, cfg['friction_coefficient'])
    base = xml.find(".//body[@name='base_Link']")
    base.set('pos', '0 0 1.6')
    base.set('quat', numbers(fixture_quat))
    ET.SubElement(xml.find('worldbody'), 'body', name='gantry_fixture', mocap='true',
                  pos='0 0 1.6', quat=numbers(fixture_quat))
    eq = xml.find('equality')
    if eq is None: eq = ET.SubElement(xml, 'equality')
    ET.SubElement(eq, 'weld', body1='base_Link', body2='gantry_fixture', solref='.002 1')
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'), assets)
    data = mujoco.MjData(model)
    joints = np.array([model.joint(n).id for n in cfg['names']])
    qa, va = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    motors = np.array([model.actuator('pd/'+n).id for n in cfg['names']])
    data.qpos[qa] = cfg['defaults']
    data.qpos[qa[:10]] = origin
    data.ctrl[motors] = data.qpos[qa]
    mujoco.mj_forward(model, data)
    ctl = SupportedPrepare(cfg)
    queue = deque(maxlen=delay+1)
    packet, done_at, holding_at = None, None, None
    peak_dq = peak_error = peak_tau = peak_active_error = peak_tilt = 0.
    base_id = model.body('base_Link').id
    last_target = origin.copy()
    max_target_step = 0.
    contacts = 0
    limit_violation = 0.
    dt = cfg['physics_dt']
    stopped = False
    with out.open('w') as f:
        for step in range(int(40/dt)):
            now = step*dt
            if step % cfg['decimation'] == 0:
                q, dq = data.qpos[qa[:10]].copy(), data.qvel[va[:10]].copy()
                event = 'prepare suspended' if step == 0 else None
                if stop_at and now >= stop_at and not stopped:
                    event, stopped = 'stop', True
                if ctl.state in ('HOLD', 'PAUSED'):
                    holding_at = now if holding_at is None else holding_at
                    if now-holding_at >= 3 and done_at is None:
                        event, done_at = 'release supported', now
                gravity = data.xmat[base_id].reshape(3,3).T @ np.array([0.,0.,-1.])
                peak_tilt = max(peak_tilt, float(np.degrees(np.arccos(np.clip(-gravity[2],-1,1)))))
                packet = ctl.tick(now, q, dq, gravity, event)
                error = float(max(abs(q-ctl.target)))
                peak_error = max(peak_error, error)
                if ctl.state not in ('RELEASE','DAMP','DONE'):
                    peak_active_error = max(peak_active_error, error)
                peak_dq = max(peak_dq, float(max(abs(dq))))
                max_target_step = max(max_target_step, float(max(abs(np.array(packet['q'])-last_target))))
                last_target = np.array(packet['q'])
                f.write(json.dumps(dict(time_s=now, state=ctl.state, q=q.tolist(), dq=dq.tolist(), packet=packet))+'\n')
                if ctl.state in ('FAULT','DONE'): break
            queue.append(packet)
            p = queue[0]
            model.actuator_gainprm[motors[:10],0] = p['kp']
            model.actuator_biasprm[motors[:10],1] = -np.array(p['kp'])
            model.actuator_biasprm[motors[:10],2] = -np.array(p['kd'])
            data.ctrl[motors[:10]] = p['q']
            data.ctrl[motors[10:]] = cfg['defaults'][10:]
            mujoco.mj_step(model, data)
            limited = model.jnt_limited[joints[:10]].astype(bool)
            limits = model.jnt_range[joints[:10]][limited]
            actual = data.qpos[qa[:10]][limited]
            limit_violation = max(limit_violation, float(np.max(np.maximum(
                limits[:,0]-actual, actual-limits[:,1]))))
            peak_tau = max(peak_tau, float(max(abs(data.actuator_force[motors[:10]]))))
            contacts += data.ncon
    expected = (['CAPTURE', 'MOVE', 'SETTLE', 'HOLD'] if stop_at is None
                else ['CAPTURE', 'MOVE', 'PAUSING', 'PAUSED'])
    expected += ['RELEASE', 'DAMP', 'DONE']
    passed = ([event['state'] for event in ctl.events] == expected and contacts == 0
              and limit_violation <= 1e-6 and peak_active_error < .12 and peak_dq <= 1.)
    return dict(passed=passed, mass=mass, delay_steps=delay, stop_at=stop_at,
                final_state=ctl.state, reason=ctl.reason, events=ctl.events,
                peak_speed=peak_dq, peak_tracking_error=peak_error, peak_torque=peak_tau,
                peak_active_tracking_error=peak_active_error, peak_fixture_tilt_deg=peak_tilt,
                max_target_step=max_target_step, contacts=contacts,
                max_joint_limit_violation_rad=limit_violation, origin_rad=origin.tolist(),
                fixture='rigid gantry at 1.6m, feet clear', fixture_quat_wxyz=list(fixture_quat),
                policy_calls=0, hardware_validated=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--bundle_dir', type=Path, required=True)
    p.add_argument('--output_dir', type=Path, required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--start', choices=('20261119', '20261125'))
    source.add_argument('--preview', type=Path, help='Read candidate joint angles from preview.json (simulation only)')
    p.add_argument('--steps', type=Path, help='Use the paired preview steps.jsonl for fixture attitude (otherwise level)')
    p.add_argument('--boundary-samples', action='store_true',
                   help='Also sample four corners of the new 0.02 rad neighborhood; not exhaustive')
    a = p.parse_args()
    cfg = configuration(a.bundle_dir)
    reports = []
    if a.steps and not a.preview:
        p.error('--steps requires --preview')
    fixture_quat = (1., 0., 0., 0.)
    if a.preview:
        origin, fixture_quat = preview_input(a.preview, a.steps, cfg)
        reference = str(a.preview)
    else:
        reference = a.start or '20261119'
        origin = RECORDED if reference == '20261119' else RECORDED_20261125
    origins = [('center', origin)]
    if a.boundary_samples:
        if not a.preview and reference != '20261125': p.error('--boundary-samples requires --preview or --start 20261125')
        for i, delta in enumerate((np.ones(10), -np.ones(10),
                                   np.array([1,-1]*5), np.array([-1,1]*5))):
            origins.append((f'corner{i}', origin+.02*delta))
    a.output_dir.mkdir(parents=True, exist_ok=False)
    for label, start in origins:
        for mass in (0., .5):
            for delay in (0, 4):
                for stop in (None, 7.):
                    report = case(cfg, mass, delay, stop,
                                  a.output_dir/f'{label}_mass{mass}_delay{delay}_stop{stop}.jsonl', start, fixture_quat)
                    report.update(start_reference=reference, sample=label)
                    reports.append(report)
                    print(json.dumps(report), flush=True)
    (a.output_dir/'summary.json').write_text(json.dumps(reports, indent=2))
    if not all(r['passed'] for r in reports): raise SystemExit('Fixture validation failed')
