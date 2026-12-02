"""Training-only forward start assistance for the fixed-low, active-arm experiment."""
import torch

# At 50 Hz: 200 ms force qualification, 200 ms forward-motion confirmation.
START_CONFIG = dict(force_n=4., duration_ticks=10, smoothing_alpha=.2,
                    stationary_vx=.03, moving_vx=.05, start_cmd=.12, weight=.25)
EVAL_FX = (0., 2., 4., 6., 8., -2., -4., -6., -8.)


class StartDetector:
    def __init__(self, n, device):
        self.filtered = torch.zeros(n, device=device)
        self.force_ticks = torch.zeros(n, device=device, dtype=torch.long)
        self.move_ticks = torch.zeros_like(self.force_ticks)
        self.started = torch.zeros(n, device=device, dtype=torch.bool)
        self.assisting = torch.zeros_like(self.started)

    def reset(self, ids):
        for value in vars(self).values():
            value[ids] = 0

    def update(self, fx, vx, before_release):
        c = START_CONFIG
        self.filtered.lerp_(vx, c['smoothing_alpha'])
        eligible = (fx >= c['force_n']) & before_release
        self.force_ticks = (self.force_ticks + 1) * eligible
        self.move_ticks = (self.move_ticks + 1) * (eligible & (self.filtered >= c['moving_vx']))
        self.started = (self.started | (self.move_ticks >= c['duration_ticks'])) & eligible
        self.assisting = (eligible & ~self.started &
            (self.assisting | ((self.force_ticks >= c['duration_ticks']) &
                               (self.filtered.abs() < c['stationary_vx']))))

    def penalty(self, command, reference):
        target = reference.clamp_min(START_CONFIG['start_cmd'])
        shortfall = (target-command).clamp_min(0.) / START_CONFIG['start_cmd']
        return -shortfall.square() * self.assisting


def configure_training_reward(cfg):
    from isaaclab.managers import RewardTermCfg
    from sfyg_active_arm_env import ActiveAction, controller

    class StartAction(ActiveAction):
        def __init__(self, action_cfg, env):
            super().__init__(action_cfg, env)
            self.detector = StartDetector(self.num_envs, self.device)

        def reset(self, env_ids=None):
            super().reset(env_ids)
            if hasattr(self, 'detector'):
                self.detector.reset(slice(None) if env_ids is None else env_ids)

        def process_actions(self, actions):
            super().process_actions(actions)
            s = self.settings
            self.detector.update(self.interval_reference[:,0]*40., self._asset.data.root_lin_vel_b[:,0],
                                 self.time() < s.settle+s.ramp+s.hold)

    def start_reward(env):
        term = controller(env)
        return term.detector.penalty(term.command[:,0],term.interval_reference[:,0])

    cfg.actions.transport.class_type = StartAction
    cfg.rewards.forward_start = RewardTermCfg(func=start_reward, weight=START_CONFIG['weight'])


def start_metrics(rows, fx):
    # Signed, sustained motion in the requested direction; report stops after a confirmed start.
    filtered = 0.
    started = moving = False
    fast = slow = stops = idle_fast = 0
    idle_motion = False
    latency = None
    for row in rows:
        t = row['time_s']
        filtered += .2*(row['velocity'][0]-filtered)
        if fx == 0 and 3. <= t < 13.:
            idle_fast = idle_fast+1 if abs(filtered) >= .05 else 0
            idle_motion |= idle_fast >= 10
        if not fx or not 3. <= t < 13.:
            continue
        speed = filtered if fx > 0 else -filtered
        fast = fast+1 if speed >= .05 else 0
        slow = slow+1 if speed < .03 else 0
        if not moving and fast >= 10:
            if not started:
                latency = round(t-3., 3)
            started = moving = True
        if moving and slow >= 10:
            moving = False
            stops += 1
    tail = [r['velocity'][0] for r in rows if 11. <= r['time_s'] < 13.]
    return dict(start_confirmed=started if fx else None, start_latency_s=latency,
                zero_force_motion=idle_motion if fx==0 else None,
                stops_before_release=stops, last2s_plateau_vx=sum(tail)/len(tail) if tail else None)
