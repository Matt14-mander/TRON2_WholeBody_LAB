"""Offline behavior cloning of the active teacher's executed longitudinal command."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from sfyg_student_core import active_student_vx_loss


class ActiveVxStudent(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.net = nn.Sequential(nn.Linear(144, 128), nn.ELU(), nn.Linear(128, 128),
                                 nn.ELU(), nn.Linear(128, 1))

    def forward(self, history144: torch.Tensor) -> torch.Tensor:
        return 0.3 * torch.tanh(self.net((history144 - self.mean) / self.scale))


def read_shards(directory):
    shards, manifest = {}, {}
    for path in sorted(directory.glob("*.pt")):
        batch = torch.load(path, map_location="cpu", weights_only=True)
        fx, fy, mz = batch["wrench_case"]
        key = (batch["seed"], fx)
        if key in shards or fy != 0 or mz != 0:
            raise ValueError(f"Duplicate or unexpected force case in {path}")
        h, y = batch["history144"], batch["executed_vx"]
        step, env = batch["step"], batch["env"]
        if (h.shape != (4000, 144) or y.shape != (4000, 1)
                or not torch.isfinite(h).all() or not torch.isfinite(y).all()
                or y.abs().max() > .300001 or (fx == 0 and y.any())):
            raise ValueError(f"Invalid history or executed velocity in {path}")
        if (step.shape != (4000,) or env.shape != (4000,)
                or step.dtype != torch.long or env.dtype != torch.long
                or env.min() < 0 or env.max() >= 4
                or not torch.equal((step * 4 + env).sort().values, torch.arange(4000))):
            raise ValueError(f"Expected four complete 1000-step episodes in {path}")
        shards[key] = (h.float(), y.float(), step)
        manifest[path.name] = dict(seed=key[0], fx=fx,
                                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if set(shards) != {(s, f) for s in (142, 143, 144) for f in (0, 8, -8)}:
        raise ValueError("Expected nine unique seed/force shards (142/143/144 x 0/+8/-8)")
    return shards, manifest


@torch.no_grad()
def evaluate(model, shards):
    rows = []
    for (seed, fx), (history, label, step) in sorted(shards.items()):
        pred = model(history)
        for phase, mask in (("whole", step >= 0), ("hold", (step >= 250) & (step < 650)),
                            ("tail", step >= 900)):
            err = pred[mask] - label[mask]
            rows.append(dict(seed=seed, split="held_out" if seed == 144 else "train",
                             fx=fx, phase=phase, frames=len(err),
                             rmse=float(err.square().mean().sqrt()), mae=float(err.abs().mean()),
                             predicted_mean=float(pred[mask].mean()), target_mean=float(label[mask].mean()),
                             predicted_rms=float(pred[mask].square().mean().sqrt()),
                             max_abs_error=float(err.abs().max())))
    return rows


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    shards, manifest = read_shards(args.data)
    train_sets = [v for (seed, _), v in shards.items() if seed in (142, 143)]
    history = torch.cat([s[0] for s in train_sets])
    labels = torch.cat([s[1] for s in train_sets])
    model = ActiveVxStudent(history.mean(0), history.std(0, unbiased=False).clamp_min(1e-3))
    model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                  input="history144", target="executed_vx", train_seeds=[142, 143],
                  held_out_seed=144, shards=manifest, device=args.device)
    (args.out/"training.json").write_text(json.dumps(config, indent=2))
    for epoch in range(1, args.epochs + 1):
        total = 0.
        for idx in torch.randperm(len(history)).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = active_student_vx_loss(model, dict(history144=history[idx], executed_vx=labels[idx]))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in epoch {epoch}")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch {epoch}/{args.epochs} train batch RMSE {(total/len(history))**.5:.6f} m/s", flush=True)
    model.cpu().eval()
    metrics = evaluate(model, shards)
    (args.out/"metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    torch.save(dict(model_state_dict=model.state_dict(), config=config), args.out/"student_vx.pt")
    torch.jit.script(model).save(str(args.out/"student_vx_jit.pt"))
    for r in metrics:
        if r["split"] == "held_out":
            print(f"seed 144 {r['fx']:+g} N {r['phase']}: RMSE {r['rmse']:.5f}, "
                  f"pred mean {r['predicted_mean']:+.5f}, target mean {r['target_mean']:+.5f} m/s")
    print("[DONE]", args.out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or not 0 < args.lr < float("inf"):
        parser.error("Use positive counts and a finite positive learning rate")
    train(args)
