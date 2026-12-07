"""Planar pulling task. Wrenches and virtual handle geometry use current base axes."""
import math
from statistics import mean

HANDLE_X_M = .25  # virtual front handle measured from base origin
SIDE_FORCES = (8., -8.)
LATERAL_CASES = [(site, fy) for fy in SIDE_FORCES for site in ('center', 'front')]
WRENCH_SCALE = (40., 40., 5.)  # 2 Nm -> 0.4 rad/s
COMMAND_BOUNDS = (.3, .3, .4)
PROBE_COMMANDS = [[0., 0., 0.], [.2, 0., 0.], [-.2, 0., 0.],
                  [0., .2, 0.], [0., -.2, 0.], [0., 0., .4], [0., 0., -.4],
                  [0., .2, .4], [0., -.2, -.4]]


def side_case(site, fy):
    return [0., fy, HANDLE_X_M * fy if site == 'front' else 0.]


def sample_wrenches(count, device):
    import torch
    group = torch.rand(count, device=device)
    def signed(low, high):
        sign = torch.where(torch.rand_like(group) < .5, -1., 1.)
        return sign * torch.empty_like(group).uniform_(low, high)
    # 15% idle, 30% longitudinal, 20% center, 20% front, 15% oblique.
    oblique = group >= .85
    fx = torch.where(((group >= .15) & (group < .45)) | oblique, signed(4., 8.), 0.)
    side_force = torch.where(torch.rand_like(group) < .5, -8., 8.)
    fy = torch.where(group >= .45, side_force, 0.)
    front = ((group >= .65) & ~oblique) | (oblique & (torch.rand_like(group) < .5))
    return torch.stack((fx, fy, torch.where(front, HANDLE_X_M * fy, 0.)), dim=1)


def configure(cfg):
    import torch
    from isaaclab.utils.math import quat_apply, quat_apply_inverse
    from sfyg_active_arm_env import ActiveAction, ActiveEnv, controller

    class HandleAction(ActiveAction):
        wrench_scale = WRENCH_SCALE
        command_bounds = COMMAND_BOUNDS
        def reset(self, env_ids=None):
            super().reset(env_ids)
            if hasattr(self, 'wrench'):
                ids = slice(None) if env_ids is None else env_ids
                self.wrench[ids] = sample_wrenches(len(self.wrench[ids]), self.device)

        def apply_actions(self):
            super().apply_actions()
            # The inherited command already includes the desired moment about base center.
            # Transfer lateral/oblique wrenches to payload COM at the same base-frame height.
            data = self._asset.data
            q = data.root_quat_w
            r = quat_apply_inverse(q, data.body_com_pos_w[:, self.payload_id] - data.root_pos_w)
            fx, fy = (self.interval_reference[:, :2] * 40.).unbind(1)
            correction = torch.zeros_like(r)
            correction[:, 2] = torch.where(fy != 0, r[:, 1]*fx - r[:, 0]*fy, 0.)
            self.zero_torque[:, 0] += quat_apply_inverse(
                data.body_quat_w[:, self.payload_id], quat_apply(q, correction))
            self._asset.set_external_force_and_torque(
                self.local_force, self.zero_torque, body_ids=[self.payload_id], is_global=False)

    class HandleEnv(ActiveEnv):
        def state(self):
            state = super().state()
            term = controller(self)
            data = term._asset.data
            w, x, y, z = data.root_quat_w.unbind(1)
            state['heading_rad'] = torch.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
            state['torque_base'] = quat_apply_inverse(data.root_quat_w, quat_apply(
                data.body_quat_w[:, term.payload_id], term.zero_torque[:, 0]))
            return state

    cfg.actions.transport.class_type = HandleAction
    cfg.rewards.yaw_tracking.weight = 12.
    return HandleEnv


def motion(rows):
    hold = [r for r in rows if 5 <= r['time_s'] < 13]
    heading = [r['heading_rad'] for r in rows if 2.999 <= r['time_s'] <= 15.001]
    turn = sum(math.atan2(math.sin(b-a), math.cos(b-a)) for a,b in zip(heading, heading[1:]))
    return dict(cmd_vy=mean(r['command'][1] for r in hold),
                cmd_wz=mean(r['command'][2] for r in hold),
                vy=mean(r['velocity'][1] for r in hold),
                wz=mean(r['velocity'][2] for r in hold), yaw_deg=math.degrees(turn))


def paired_report(reports, seed):
    pairs = []
    for site, fy in LATERAL_CASES:
        if site != 'center':
            continue
        def index(which):
            return {(r['episode'], r['environment']):r for r in reports if r['case']==side_case(which, fy)}
        center, front = index('center'), index('front')
        if center.keys() != front.keys():
            raise ValueError('Unmatched center/front episodes')
        for (episode, env), c in center.items():
            f = front[episode, env]
            change = ({k:f['motion'][k]-v for k,v in c['motion'].items()}
                      if c['completed'] and f['completed'] else None)
            pairs.append(dict(seed=seed+episode, env=env, fy=fy, center=c.get('motion'),
                              front=f.get('motion'), front_minus_center=change))
    return pairs
