"""Command schedules used by the isolated SFYG yaw experiment."""
import torch


def targets(case, seconds, rates):
    """Time is measured from each environment's physical reset."""
    active = (seconds >= 3.) & (seconds < 15.)
    command = rates.new_zeros(rates.numel(), 3)
    if case == "side_pos":
        command[:, 1] = .15 * active
    elif case == "handoff":
        command[:, 2] = torch.where(seconds < 5., -.6, -.3) * (seconds < 15.)
    else:
        command[:, 2] = rates * active
    return command


def command_class(base, case, seed):
    """Keep the installed Isaac velocity term and its original sampling on ordinary episodes."""
    class YawCommand(base):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.selected = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.started = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.onset = torch.full_like(self.started, -1)
            self.quiet_steps = torch.zeros_like(self.started)
            self.rate = torch.zeros(self.num_envs, device=self.device)
            self.generator = torch.Generator(device=self.device).manual_seed(seed)
            self.case = case

        def _resample_command(self, env_ids):
            super()._resample_command(env_ids)
            ids = torch.as_tensor(env_ids, device=self.device)
            fresh = ids[self.command_counter[ids] == 0]
            if len(fresh):
                n = len(fresh)
                self.started[fresh] = self._env.common_step_counter
                self.onset[fresh] = -1
                self.quiet_steps[fresh] = 0
                if case == "B":
                    self.selected[fresh] = torch.rand(n, generator=self.generator, device=self.device) < .25
                    choices = self.rate.new_tensor([-.4,-.3,-.2,.2,.3,.4])
                    self.rate[fresh] = choices[torch.randint(6,(n,),generator=self.generator,device=self.device)]
                else:
                    self.selected[fresh] = True
                    self.rate[fresh] = .3 if case == "direct_pos" else -.3
            self._apply_schedule(ids[self.selected[ids]])

        def _apply_schedule(self, ids):
            seconds = (self._env.common_step_counter - self.started[ids]) * self._env.step_dt
            if case == "B":
                # Until an actual quiet start, keep requesting zero. Count physics
                # observations in _update_command only, never again on resampling.
                # End at episode age 15 s even when settling takes longer.
                seconds = torch.where(self.onset[ids] < 0, 0., seconds)
            command = targets(case, seconds, self.rate[ids])
            self.vel_command_b[ids] = command
            self.is_heading_env[ids] = False
            self.is_standing_env[ids] = (command == 0).all(dim=1)

        def _update_command(self):
            super()._update_command()
            ids = self.selected.nonzero().flatten()
            if case == "B":
                data = self.robot.data
                quiet = (data.root_lin_vel_b[ids,:2].abs()<.05).all(1) & (data.root_ang_vel_b[ids,2].abs()<.1)
                self.quiet_steps[ids] = (self.quiet_steps[ids]+1)*quiet
                tick = self._env.common_step_counter
                dt = self._env.step_dt
                age = (tick-self.started[ids])*dt
                ready = (age >= 3.) & (age < 15.) & (self.quiet_steps[ids]*dt >= .5)
                self.onset[ids[ready & (self.onset[ids]<0)]] = tick
            self._apply_schedule(ids)

    return YawCommand
