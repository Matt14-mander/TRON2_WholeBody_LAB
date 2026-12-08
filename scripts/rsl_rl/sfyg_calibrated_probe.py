"""Score measured Isaac probe trajectories against the calibrated body-speed target."""
import argparse
from collections import defaultdict
from copy import deepcopy
from itertools import groupby
import json
from pathlib import Path

from sfyg_active_arm_core import summarize, validate_probe
from sfyg_handle_task import PROBE_COMMANDS


def calibrated_contract(original):
    contract = deepcopy(original)
    contract['probe_commands'] = [[x, .25 if y > 0 else -.25 if y < 0 else 0., z]
                                  for x, y, z in PROBE_COMMANDS]
    contract['probe_lateral_body_target_m_s'] = .20
    return contract


def score(rows, vector, joint):
    target = list(vector)
    if vector[1]:
        target[1] *= .8
    # Scale the reference on the recorded ramp as well as on the plateau.
    scored = [dict(r, command=[r['command'][0], r['command'][1]*.8, r['command'][2]])
              for r in rows] if vector[1] else rows
    result = summarize(scored, joint != -2)
    if vector[1] and result['completed']:
        wz = result['mean_velocity'][2]
        result['yaw_response'] = (wz > .30 if vector[2] > 0 else
                                  wz < -.30 if vector[2] < 0 else abs(wz) < .05)
        result['passed'] &= result['yaw_response']
    return dict(result, body_target=target)


def load(path):
    def read(name):
        return json.loads((path/name).read_text())
    report = read('evaluation.json')
    run = read('run.json')
    if (report['contract'] != run['contract'] or report['mode'] != 'probe'
            or report['simulator'] != 'isaac' or not report['frozen_weights_verified']
            or not read('completion.json')['completed']):
        raise ValueError(f'Incomplete or inconsistent Isaac probe: {path}')
    return run


def main(base, scan, output):
    first, second = load(base), load(scan)
    c1, c2 = deepcopy(first['contract']), deepcopy(second['contract'])
    c1.pop('probe_commands')
    c2.pop('probe_commands')
    if c1 != c2 or first['sources'] != second['sources']:
        raise ValueError('Mismatched simulation sources or settings')
    args = first['arguments']
    for k in ('seed','episodes','num_envs','profile','amplitude','handle_omni'):
        if args[k] != second['arguments'][k]:
            raise ValueError(f'Unpaired runs: {k}')
    contract = calibrated_contract(c1)
    expected = {(tuple(v),j,e,i) for v in contract['probe_commands']
                for j in (-2,0,1,2,3,4,5,-1) for e in range(args['episodes'])
                for i in range(args['num_envs'])}
    reports = []
    for path in (base, scan):
        with (path/'steps.jsonl').open() as stream:
            records = (json.loads(line) for line in stream)
            for (v,j,e), group in groupby(records, lambda r:(tuple(r['case']),r['joint'],r['episode'])):
                if list(v) not in contract['probe_commands'] or bool(v[1]) != (path == scan):
                    continue
                envs = defaultdict(list)
                for row in group:
                    envs[row['environment']].append(row)
                for i, rows in envs.items():
                    expected.remove((v,j,e,i))
                    if any(b['time_s'] <= a['time_s'] for a,b in zip(rows,rows[1:])):
                        raise ValueError('Unordered or duplicate samples')
                    if any(abs(a-b) > 1e-5 for row in rows if 6 <= row['time_s'] < 14
                           for a,b in zip(row['command'],v)):
                        raise ValueError(f'Executed plateau command differs from {v}')
                    result = score(rows,v,j)
                    reports.append(dict(environment=i,episode=e,case=list(v),joint=j,**result))
    if expected:
        raise ValueError(f'Missing {len(expected)} probe trials')
    result = dict(contract=contract, simulator='isaac', mode='probe', reports=reports,
                  passed=all(r['passed'] for r in reports), frozen_weights_verified=True,
                  sources=[str(base.resolve()),str(scan.resolve())],hardware_acceptance=False)
    with output.open('x') as stream:
        json.dump(result,stream,allow_nan=False)
    print(f"Passed {sum(r['passed'] for r in reports)}/{len(reports)}; {output}")
    for r in reports:
        if not r['passed']:
            print(r)
    validate_probe(result,contract)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','scan','output'):
        parser.add_argument(name,type=Path)
    a = parser.parse_args()
    main(a.base,a.scan,a.output)
