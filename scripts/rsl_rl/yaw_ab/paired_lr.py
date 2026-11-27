"""Pair actual Adam step sizes, including the original KL-adaptive schedule."""
from contextlib import contextmanager
import json


@contextmanager
def paired_rates(algorithm, group, output):
    original = output.parent/'A'/'optimizer_rates.json'
    expected = json.loads(original.read_text()) if group == 'B' else None
    trace = []
    handles = []

    def install(name, optimizer):
        def before_step(opt, args, kwargs):
            if expected is not None:
                i = len(trace)
                if i >= len(expected) or expected[i][0] != name:
                    raise RuntimeError('Optimizer step sequence differs between A and B')
                rates = expected[i][1]
                if len(rates) != len(opt.param_groups):
                    raise RuntimeError('Optimizer parameter groups differ between A and B')
                for params, rate in zip(opt.param_groups, rates):
                    params['lr'] = rate
                if name == 'ppo':
                    algorithm.learning_rate = rates[0]
            trace.append([name,[float(params['lr']) for params in opt.param_groups]])
        handles.append(optimizer.register_step_pre_hook(before_step))

    try:
        install('ppo',algorithm.optimizer)
        if algorithm.extra_optimizer is not None:
            install('encoder',algorithm.extra_optimizer)
        yield
        if not trace or (expected is not None and trace != expected):
            raise RuntimeError('Incomplete paired optimizer schedule')
        (output/'optimizer_rates.json').write_text(json.dumps(trace))
    finally:
        for handle in handles: handle.remove()
