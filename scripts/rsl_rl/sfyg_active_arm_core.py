"""Active-arm experiment contract. No locomotion or legacy teacher edits."""
from dataclasses import dataclass, asdict
import math
import torch

PROBE_COMMANDS = ([0.,0.,0.],[.2,0.,0.],[-.2,0.,0.],[0.,.15,0.],[0.,-.15,0.],[0.,0.,.3],[0.,0.,-.3])
ROBUST_CHECKPOINT_SHA = '09874b232d6f0b5834724129b24b4a307b84d9395aa408b6440b702ac9266114'
ROBUST_POLICY_SHA = '7e349aa6b3fe2cc62a77e874a26bb4c5742bd774d669d2120bab162d9d17809b'

@dataclass(frozen=True)
class ActiveSettings:
    amplitude: float = .15
    rate: float = .4
    frequency: float = .2
    dt: float = .02
    horizon: float = 20.
    profile: str = 'omni'

    @property
    def probe_commands(self):
        return PROBE_COMMANDS[:3] if self.profile == 'longitudinal' else PROBE_COMMANDS

    @property
    def force_bounds(self):
        return [8.,0.,0.] if self.profile == 'longitudinal' else [8.,4.,1.]

    @property
    def evaluation_wrenches(self):
        if self.profile == 'longitudinal':
            return [[fx,0.,0.] for fx in (0.,4.,-4.,8.,-8.)]
        return [[0.,0.,0.],[4.,0.,0.],[-4.,0.,0.],[8.,0.,0.],
                [0.,4.,0.],[0.,-4.,0.],[0.,0.,1.],[0.,0.,-1.]]

    def validate(self):
        if self.profile not in ('omni','longitudinal'):
            raise ValueError('Unknown active teacher profile')
        if not all(math.isfinite(x) for k,x in asdict(self).items() if k != 'profile'):
            raise ValueError('Nonfinite active settings')
        if not (0 < self.amplitude <= .3 and 0 < self.rate <= .8 and
                0 < self.frequency <= .5 and self.dt == .02 and self.horizon == 20.):
            raise ValueError('Unsupported bounded active-arm envelope')
        return self


def execute(raw, previous_target, nominal, limits, settings, command_bounds=None):
    """raw: physical base velocity3 + arm offset6 radians; slew before PD queue."""
    if raw.shape[-1] != 9 or not torch.isfinite(raw).all():
        raise ValueError('Finite raw action9 required')
    if command_bounds is None:
        command_bounds = [.3,0.,0.] if settings.profile == 'longitudinal' else [.3,.15,.4]
    bounds = raw.new_tensor(command_bounds)
    command = torch.maximum(torch.minimum(raw[..., :3], bounds), -bounds)
    desired = nominal + raw[..., 3:].clamp(-settings.amplitude, settings.amplitude)
    desired = torch.maximum(torch.minimum(desired, limits[..., 1]-.01), limits[..., 0]+.01)
    target = previous_target + (desired-previous_target).clamp(-settings.rate*settings.dt, settings.rate*settings.dt)
    return command, target


def probe_action(time, joint, command, settings):
    """3s settle, smooth onset, return by 17s, 3s stationary tail. joint -1 = all; -2 = held."""
    raw = torch.zeros(9)
    t = float(time)
    ramp = max(0., min(1., (t-3.)/2., (17.-t)/2.))
    raw[:3] = torch.tensor(command)*ramp
    if joint != -2:
        for j in range(6):
            if joint in (-1, j):
                raw[3+j] = settings.amplitude*ramp*math.sin(2*math.pi*settings.frequency*(t-3.) + (j*.5 if joint == -1 else 0.))
    return raw


def summarize(rows, moving):
    """Predeclared diagnostic gates, NOT hardware acceptance."""
    if not rows:
        return dict(passed=False, reason='empty')
    x = torch.tensor([r['velocity'] for r in rows])
    c = torch.tensor([r['command'] for r in rows])
    mask = torch.tensor([5 <= r['time_s'] < 15 for r in rows])
    complete = len(rows) == 1000 and not any(r['failed'] for r in rows)
    rmse = ((x[mask]-c[mask]).square().mean(0).sqrt()).tolist() if mask.any() else [None]*3
    peak = max(r['tilt_deg'] for r in rows)
    tracking = max(r['arm_tracking_error'] for r in rows)
    excursion = max(r['arm_excursion'] for r in rows)
    mean=x[mask].mean(0) if mask.any() else torch.zeros(3)
    requested=c[mask].mean(0) if mask.any() else torch.zeros(3)
    progress=all(abs(float(req))<.03 or float(got*req)> .5*float(req*req) for got,req in zip(mean,requested))
    tail=torch.tensor([r['velocity'] for r in rows if r['time_s']>=18.])
    stopped=bool(tail.numel() and torch.all(tail.square().mean(0).sqrt()<torch.tensor([.05,.05,.1])))
    passed = complete and progress and stopped and peak < 15 and tracking < .12 and all(v < b for v,b in zip(rmse,[.1,.1,.2])) and (not moving or excursion > .03)
    return dict(passed=passed, completed=complete, velocity_rmse=rmse, max_tilt_deg=peak,
                mean_velocity=mean.tolist(),progress=progress,release_stable=stopped,
                max_arm_tracking_error_rad=tracking, max_arm_excursion_rad=excursion)


def longitudinal_tracking(rows, fx):
    plateau = [r['velocity'][0] for r in rows if 5 <= r['time_s'] < 13]
    tail = [r for r in rows if r['time_s'] >= 18]
    target = fx / 40.
    mean = sum(plateau)/len(plateau) if plateau else None
    return dict(target_vx=target, plateau_vx=mean,
                force_progress=mean is not None and (target == 0 or mean/target > .5),
                tail_vx_rms=math.sqrt(sum(r['velocity'][0]**2 for r in tail)/len(tail)) if tail else None,
                tail_cmd_vx_rms=math.sqrt(sum(r['command'][0]**2 for r in tail)/len(tail)) if tail else None)


def contract(low_sha, settings):
    return dict(schema='sfyg_active_arm_v1', low_policy_sha256=low_sha, settings=asdict(settings),
        actor_width=147, critic_width=177, action_width=9, frozen_low=True,
        history='8x18 oldest first: q-nominal,dq,last executed target-nominal; zero reset',
        action='physical vx/vy/wz + six nominal-relative joint targets, bounded and slew-limited',
        executed_base_axes=['vx'] if settings.profile == 'longitudinal' else ['vx','vy','wz'],
        privilege='payload COM externally applied Fx,Fy,Mz in current base axes / [40,40,10]',
        scope='bounded active-arm PAINT baseline; not exact paper reproduction or hardware acceptance')


def validate_probe(report, expected_contract):
    settings = ActiveSettings(**expected_contract.get('settings', {})).validate()
    commands = expected_contract.get('probe_commands', settings.probe_commands)
    required={(tuple(c),j) for c in commands for j in (-2,0,1,2,3,4,5,-1)}
    rows=report.get('reports',[])
    seen={(tuple(r.get('case',[])),r.get('joint')) for r in rows}
    if (report.get('contract')!=expected_contract or report.get('simulator')!='isaac'
        or report.get('mode')!='probe' or not report.get('passed')
        or not report.get('frozen_weights_verified') or seen!=required
        or not all(r.get('passed') and r.get('completed') for r in rows)):
        raise ValueError('Matching complete passing Isaac adaptation probe required; no bypass')
