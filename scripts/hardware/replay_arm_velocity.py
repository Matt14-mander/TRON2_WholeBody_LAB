"""Offline CAN velocity guard comparison. Does not import or open SocketCAN."""
import argparse
from collections import deque
import json
from pathlib import Path
import struct

from monitor_sfyg_arm import VelocityGuard


def replay(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    guard = VelocityGuard()
    peak = [0.] * 6
    failures = []
    count = 0
    for row in rows:
        if row.get("error") or row.get("remote"):
            continue
        i = row["id"]-0x251
        if 0 <= i < 6:
            speed = struct.unpack_from(">h", bytes.fromhex(row["data_hex"]))[0]/1000
            try:
                guard.observe(i, row["can_timestamp_s"], speed)
            except RuntimeError as exc:
                failures.append(str(exc))
            peak = [max(a, b) for a, b in zip(peak, guard.mean_abs)]
            count += 1
    old = []
    for phase in (0., .004, .008, .012, .016):
        latest, window = {}, deque()
        k = windows = repeats = 0
        previous = set()
        t = rows[0]["receive_monotonic_s"]+phase
        while t <= rows[-1]["receive_monotonic_s"]:
            while k < len(rows) and rows[k]["receive_monotonic_s"] <= t:
                r = rows[k]
                if 0x251 <= r["id"] <= 0x256 and not (r.get("error") or r.get("remote")):
                    latest[r["id"]] = r
                k += 1
            if len(latest) == 6:
                hits = {(i, r["can_timestamp_s"]) for i, r in latest.items()
                        if abs(struct.unpack_from(">h", bytes.fromhex(r["data_hex"]))[0]/1000) >= .05}
                repeats += bool(hits & previous)
                previous = hits
                window.append((t, bool(hits)))
                while window and t-window[0][0] > .100001:
                    window.popleft()
                windows += sum(b for _, b in window) >= 3
            t += .02
        old.append(dict(phase_s=phase, fault_windows=windows, repeated_bad_frames=repeats))
    return dict(source=str(path), velocity_frames=count, old_polling_replays=old,
                new_faults=failures, peak_motor_mean_abs_200ms=peak,
                hardware_acceptance=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
