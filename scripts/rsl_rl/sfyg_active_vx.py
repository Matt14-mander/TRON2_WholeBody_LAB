"""C-only supervised PPO for the longitudinal active teacher (50 Hz)."""
import json
import math
from statistics import median

import torch
from torch.nn.functional import smooth_l1_loss


class StartWeights:
    """One signed start per episode. Keep state across PPO rollout boundaries."""

    def __init__(self, n, device):
        self.speed = torch.zeros(n, device=device)
        self.qualified = torch.zeros_like(self.speed)
        self.fast = torch.zeros_like(self.speed)
        self.fade = torch.zeros_like(self.speed)
        self.active = torch.zeros_like(self.speed, dtype=torch.bool)

    def step(self, t, ref, vx):
        for value in vars(self).values():
            value.masked_fill_(t == 0, 0)
        self.speed.lerp_(vx, .2)
        still = self.speed.abs() < .03
        eligible = (t >= 3) & (t < 13) & (ref.abs() >= .1)
        self.qualified = (self.qualified + 1) * eligible
        # Latch a start even if the robot moved before reaching 4 N.
        self.fast = (self.fast + 1) * (ref.sign() * self.speed >= .05)
        self.fade += ((self.fade > 0) | (self.fast >= 10)).float()
        self.active |= eligible & still & (self.qualified >= 10) & (self.fade == 0)
        weight = (1 - self.fade / 10).clamp_min(0) * self.active * eligible
        zero = (ref == 0) & still & (t > 3) & ((t < 13) | (t >= 15))
        return torch.stack((zero.float(), weight * (ref > 0), weight * (ref < 0)), -1)


def auxiliary(mu, ref, weights):
    loss = smooth_l1_loss(mu / .2, ref / .2, beta=.25, reduction='none')
    counts = (weights > 0).sum(0)
    means = (loss[:, None] * weights).sum(0) / counts.clamp_min(1)
    return means.sum() / (counts > 0).sum().clamp_min(1), counts


def row_norm(loss, head):
    w, b = torch.autograd.grad(loss, (head.weight, head.bias), retain_graph=True)
    return torch.cat((w[0], b[:1])).norm().item()


def calibrate(pairs):
    if len(pairs) < 4 or not all(math.isfinite(x) for pair in pairs for x in pair):
        raise ValueError('Need at least four finite minibatches containing zero and both starts')
    ppo, aux = map(median, zip(*pairs))
    if min(ppo, aux) <= 1e-8:
        raise ValueError('Degenerate vx gradient norm')
    return dict(weight=.5 * ppo / aux, ratio=.5, median_ppo=ppo, median_aux=aux,
                minibatches=len(pairs), gradient_norm_pairs=pairs)


def update(alg, weights, coefficient=None):
    """Fixed-rate PPO. Shuffle supervision and transitions with identical indices."""
    store = alg.storage
    actor = alg.actor_critic
    weights = weights.flatten(0, 1)
    batches = torch.randperm(len(weights), device=weights.device).chunk(alg.num_mini_batches)
    pairs = []
    losses = []
    for _ in range(1 if coefficient is None else alg.num_learning_epochs):
        for idx in batches:
            def take(tensor):
                return tensor.flatten(0, 1)[idx]

            obs = take(store.observations)
            actor.act(obs)
            logp = actor.get_actions_log_prob(take(store.actions))
            ratio = (logp - take(store.actions_log_prob).flatten()).exp()
            advantage = take(store.advantages).flatten()
            clip = alg.clip_param
            surrogate = torch.maximum(-advantage * ratio,
                                      -advantage * ratio.clamp(1-clip, 1+clip)).mean()
            aux, counts = auxiliary(actor.action_mean[:, 0], obs[:, -3], weights[idx])
            if coefficient is None:
                if (counts > 0).all():
                    pairs.append([row_norm(surrogate, actor.actor[-1]), row_norm(aux, actor.actor[-1])])
                continue
            value = actor.evaluate(take(store.critic_obs))
            old = take(store.values)
            target = take(store.returns)
            clipped = old + (value-old).clamp(-clip, clip)
            value_loss = torch.maximum((value-target).square(), (clipped-target).square()).mean()
            loss = (surrogate + alg.value_loss_coef * value_loss
                    - alg.entropy_coef * actor.entropy.mean() + coefficient * aux)
            alg.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), alg.max_grad_norm, error_if_nonfinite=True)
            alg.optimizer.step()
            losses.append(aux.detach())
    store.clear()
    return pairs, torch.stack(losses).mean().item() if losses else None


def train(runner, term, env, args, out, experiment):
    from sfyg_teacher_core import fingerprint

    alg = runner.alg
    if (alg.schedule != 'fixed' or not alg.use_clipped_value_loss or alg.anneal_lr
            or alg.early_stop or alg.encoder.num_output_dim or runner.num_commands):
        raise ValueError('C requires the fixed longitudinal PPO configuration')
    before = fingerprint(alg.actor_critic)
    pairs = []
    coefficient = None
    # 28 x 24 ticks cover the rise and full hold. Restart from the training seed.
    with (out/'training.jsonl').open('x') as log:
        for phase, iterations in [('calibration', 28), ('train', args.max_iterations)]:
            with torch.inference_mode():
                env.reset(seed=args.seed)
                obs = runner.env.get_observations()
                if phase == 'train' and args.mode == 'smoke':
                    # Exercise supervised updates within the two-update smoke budget.
                    for _ in range(250):
                        obs, _, _, _ = runner.env.step(alg.actor_critic.act_inference(obs['policy']))
            detector = StartWeights(env.num_envs, env.device)
            totals = [0, 0, 0]
            for iteration in range(1, iterations+1):
                weights = []
                with torch.inference_mode():
                    for _ in range(runner.num_steps_per_env):
                        weights.append(detector.step(term.time(), obs['policy'][:, -3],
                                                     term._asset.data.root_lin_vel_b[:, 0]))
                        actions = alg.act(obs['policy'], obs['obsHistory'].flatten(1),
                                          obs['commands'], obs['critic'])
                        obs, rewards, dones, infos = runner.env.step(actions)
                        alg.process_env_step(rewards, dones, infos, obs['policy'])
                    alg.compute_returns(obs['critic'])
                weights = torch.stack(weights)
                counts = (weights > 0).sum((0, 1)).tolist()
                totals = [a+b for a,b in zip(totals, counts)]
                gradients, loss = update(alg, weights, coefficient)
                pairs.extend(gradients)
                record = dict(phase=phase, iteration=iteration, zero_pos_neg=counts,
                              auxiliary_loss=loss, weight=coefficient)
                print('[C]', record, flush=True)
                print(json.dumps(record, allow_nan=False), file=log, flush=True)
                if phase == 'train' and iteration in (50, 100, args.max_iterations):
                    runner.updates = iteration
                    runner.save(out/f'model_{iteration}.pt')
            if phase == 'calibration':
                if fingerprint(alg.actor_critic) != before or alg.optimizer.state:
                    raise RuntimeError('Parent changed during calibration')
                result = calibrate(pairs)
                result.update(zero_pos_neg=totals, parent_unchanged=True)
                coefficient = experiment['vx_weight'] = result['weight']
                (out/'calibration.json').write_text(json.dumps(result, indent=2, allow_nan=False))
                print('[CALIBRATED] lambda_vx=', coefficient, flush=True)


def overshoot(rows, fx):
    filtered = peak = 0.
    for row in rows:
        filtered += .2 * (row['velocity'][0] - filtered)
        if 3 <= row['time_s'] < 13:
            speed = filtered * (1 if fx > 0 else -1) if fx else abs(filtered)
            peak = max(peak, speed)
    return dict(peak_signed_ema=peak, overshoot=max(0., peak-abs(fx)/40))
