"""Compare matched two-row teacher episodes before and after zero-reference yaw gating."""
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

from sfyg_handle_execution import RULE


def compare(base, gated):
    args = [json.loads((d/'run.json').read_text())['arguments'] for d in (base,gated)]
    reports = [json.loads((d/'evaluation.json').read_text()) for d in (base,gated)]
    before, after = reports
    if (not all(r['frozen_weights_verified'] for r in reports) or before['contract'] != after['contract']
            or before.get('handle_execution') or after.get('handle_execution') != RULE
            or not after.get('executed_vy_wz_verified')
            or hashlib.sha256(Path(args[0]['teacher_checkpoint']).read_bytes()).hexdigest() != after['execution_parent_sha256']):
        raise ValueError('Model lineage, execution audit or simulation contract mismatch')
    cases = [(0,0,0),(8,0,0),(-8,0,0),(0,8,0),(0,-8,0),(0,8,2),(0,-8,-2)]
    expected = {(c,s,i) for c in cases for s in (142,143,144) for i in range(4)}
    tables = []
    for a,r in zip(args,reports):
        t = {(tuple(row['case']),a['seed']+row['episode'],row['environment']):row for row in r['reports']}
        if set(t)!=expected or len(r['reports'])!=84:
            raise ValueError('Expected 84 unique paired episodes')
        tables.append(t)
    for title,subset in (('All',(142,143,144)),('Seed 144',(144,))):
        print(title)
        for case in cases:
            keys = sorted(k for k in expected if k[0]==case and k[1] in subset)
            matched = [k for k in keys if all(t[k]['completed'] for t in tables)]
            for name,t in zip(('native','gated'),tables):
                group = [t[k] for k in keys]
                result = dict(complete=f"{sum(r['completed'] for r in group)}/{len(group)}")
                if case[1]:
                    result['motion_pass'] = sum(r['completed'] and r['lateral_progress'] and r['yaw_command']
                                                and r['yaw_response'] for r in group)
                    if matched:
                        result.update({f:round(mean(t[k]['motion'][f] for k in matched),4)
                                       for f in ('cmd_vy','vy','cmd_wz','wz','yaw_deg')})
                elif case[0]:
                    starts = [r['start_latency_s'] for r in group if r['start_confirmed']]
                    result.update(starts=len(starts), median_latency_s=median(starts) if starts else None,
                                  restops=sum(r['stops_before_release'] for r in group))
                else:
                    result['idle_vx_motion'] = sum(r['zero_force_motion'] for r in group)
                print(case,name,result)
            if case[1] and matched:
                delta = mean(tables[1][k]['motion']['yaw_deg']-tables[0][k]['motion']['yaw_deg'] for k in matched)
                print(f'  paired yaw change {delta:+.2f} deg ({len(matched)}/{len(keys)} pairs)')
    print('Frame audit passed: executed vy, zero-Mz wz and nonzero-Mz wz.')


if __name__ == '__main__':
    compare(Path(sys.argv[1]),Path(sys.argv[2]))
