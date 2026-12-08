"""Compare the same center-pull trials under native and two command interventions."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean

PHASES = (("rise",3,5), ("hold",5,13), ("release",13,15), ("tail",15,20))


def read(folder, setup, seed):
    tracks = defaultdict(list)
    with (folder/"steps.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            fx, fy, mz = r["case"]
            if not fx and fy and (not mz or fy == -8):
                tracks[(fy,mz,seed+r["episode"],r["environment"])].append(r)
    values = {}
    for (fy,mz,s,i), rows in tracks.items():
        last = rows[-1]
        complete = len(rows)==1000 and not last["failed"]
        if mz:
            if not complete:
                print("Right-front incomplete:",setup,"seed",s,"env",i,"end_s",last["time_s"],
                      "failed",last["failed"],"tilt_deg",round(last["tilt_deg"],2),
                      "end_reasons",last.get("end_reasons","not recorded"))
            continue
        for phase,lo,hi in PHASES:
            # Rows describe the preceding 20 ms control interval.
            part = [r for r in rows if lo+1e-4 < r["time_s"] <= hi+1e-4]
            if not part:
                continue
            before = [r for r in rows if r["time_s"] <= lo+1e-4]
            headings = [r["heading_rad"] for r in before[-1:]+part]
            yaw = math.degrees(sum(math.atan2(math.sin(b-a),math.cos(b-a))
                                   for a,b in zip(headings,headings[1:])))
            values[(fy,s,i,phase)] = dict(complete=complete,
                cmd_vy=mean(r["command"][1] for r in part),vy=mean(r["velocity"][1] for r in part),
                cmd_wz=mean(r["command"][2] for r in part),wz=mean(r["velocity"][2] for r in part),
                peak_cmd_wz=max(abs(r["command"][2]) for r in part),yaw_deg=yaw)
    return values


def report(native, out):
    groups = {"native":native, **{n:out/n for n in ("zero_wz","zero_wz_vy70","front_right")}}
    base_args = json.loads((native/"run.json").read_text())["arguments"]
    results = {}
    for n,folder in groups.items():
        args = json.loads((folder/"run.json").read_text())["arguments"]
        for k in ("teacher_checkpoint","low_checkpoint","episodes","num_envs","seed"):
            if args[k] != base_args[k]:
                raise ValueError(f"Unpaired {k} for {n}")
        if not json.loads((folder/"completion.json").read_text())["frozen_weights_verified"]:
            raise ValueError(f"Unverified low: {n}")
        vals = read(folder,n,args["seed"])
        if n!="front_right":
            results[n] = vals
    with (out/"trial_phases.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        fields = ("cmd_vy","vy","cmd_wz","wz","peak_cmd_wz","yaw_deg")
        writer.writerow(("group","fy","seed","env","phase","complete",*fields))
        for n,table in results.items():
            for key,v in sorted(table.items()):
                writer.writerow((n,*key,v["complete"],*(v[k] for k in fields)))
    for label,seed in (("All",None),("Seed 144",144)):
        print(label,"paired means; dYaw = phase turn minus native, degrees")
        print("Fy phase group complete/all cmd_vy vy cmd_wz wz peak_abs_cmd_wz(mean) yaw_deg dYaw")
        for fy in (8,-8):
            for phase,_,_ in PHASES:
                keys = [k for k in results["native"] if k[0]==fy and k[3]==phase and (seed is None or k[1]==seed)]
                matched = [k for k in keys if all(t.get(k,{}).get("complete") for t in results.values())]
                total = base_args["num_envs"] * (base_args["episodes"] if seed is None else 1)
                for n,t in results.items():
                    stats = ([mean(t[k][field] for k in matched) for field in fields] +
                             [mean(t[k]["yaw_deg"]-results["native"][k]["yaw_deg"] for k in matched)]) if matched else []
                    print(f"{fy:+} {phase} {n} {len(matched)}/{total}",*(f"{v:+.4f}" for v in stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    report(a.native,a.out)
