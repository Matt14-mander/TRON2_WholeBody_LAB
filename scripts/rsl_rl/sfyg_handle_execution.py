"""Create an evaluation checkpoint with a reference-Mz execution rule and identical weights."""
import argparse
import hashlib
from pathlib import Path

import torch

RULE = "zero_wz_at_zero_reference_mz"


def apply_rule(raw, reference):
    command = raw.clone()
    command[:, 2].masked_fill_(reference[:, 2] == 0, 0.)
    return command


def prepare(parent, output):
    saved = torch.load(parent, map_location="cpu", weights_only=False)
    if (saved.get("head_training", {}).get("updated_rows") != [1,2] or
            saved.get("sfyg_active_contract", {}).get("settings", {}).get("profile") != "omni" or
            saved.get("development_only") or "handle_execution" in saved):
        raise ValueError("Expected the original two-row fitted omni teacher")
    saved["handle_execution"] = RULE
    saved["execution_parent_sha256"] = hashlib.sha256(parent.read_bytes()).hexdigest()
    with output.open("xb") as stream:
        torch.save(saved, stream)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    prepare(args.parent, args.output)
