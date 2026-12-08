"""Print paired handle results and longitudinal regression for a completed teacher evaluation."""
import json
from pathlib import Path
from statistics import mean, median
import sys


def summarize(folder):
    report = json.loads((folder/"evaluation.json").read_text())
    pairs = json.loads((folder/"paired.json").read_text())
    seed0 = json.loads((folder/"run.json").read_text())["arguments"]["seed"]
    for label, seed in (("All",None),("Seed 144",144)):
        print(label)
        rows = [r for r in report["reports"] if seed is None or seed0+r["episode"] == seed]
        for fy in (8,-8):
            for site,front in (("center",False),("front",True)):
                group = [r for r in rows if r["case"][1]==fy and bool(r["case"][2])==front]
                good = [r for r in group if r["completed"]]
                values = {k:round(mean(r["motion"][k] for r in good),4)
                          for k in ("cmd_vy","vy","cmd_wz","wz","yaw_deg")} if good else {}
                hits = sum(all(r[k] for k in ("lateral_progress","yaw_command","yaw_response")) for r in good)
                print(f"Fy {fy:+} {site}: complete {len(good)}/{len(group)}, motion pass {hits}/{len(group)}",values)
            matched = [p["front_minus_center"] for p in pairs if p["fy"]==fy
                       and (seed is None or p["seed"]==seed) and p["front_minus_center"] is not None]
            if matched:
                print("paired front-center", {k:round(mean(p[k] for p in matched),4) for k in ("vy","wz","yaw_deg")})
        for fx in (8,-8,0):
            group = [r for r in rows if r["case"]==[fx,0,0]]
            if fx:
                starts = [r["start_latency_s"] for r in group if r["start_confirmed"]]
                print(f"Fx {fx:+}: starts {len(starts)}/{len(group)}, median latency",
                      median(starts) if starts else "--", "restops",sum(r["stops_before_release"] for r in group))
            else:
                print(f"Idle vx motion {sum(r['zero_force_motion'] for r in group)}/{len(group)}")
    print("Frozen low verified",report["frozen_weights_verified"])


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
