"""Train a propagator model on the 128 x 128 fields.

    python train.py local [epochs] [width]       uniform medium + near correction
    python train.py tree  [epochs] [width]       the same + far field from the quadtree

The local model gets a wider near-correction network so that both models have about the same number of parameters.
Checkpoints and logs go to results/.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path("results")


def count(net):
    return sum(p.numel() for p in net.parameters())


def build(kind, width=32):
    """tree, or local with a near network widened until the parameter counts agree."""
    if kind == "tree":
        return model.Propagator(far=True, width=width)
    target = count(model.Propagator(far=True, width=width))
    hidden = width
    while count(model.Propagator(far=False, width=width, near_hidden=hidden)) < target:
        hidden += 1
    return model.Propagator(far=False, width=width, near_hidden=hidden)


def load(name):
    d = np.load(f"data/{name}.npz")
    return dict(V=torch.tensor(d["V"]), f=torch.tensor(d["f"]), u=torch.tensor(d["u"]), xi=d["xi"])


def relative_error(prediction, truth):
    """One number per field and source: ||u_pred - u|| / ||u||."""
    return ((prediction - truth).pow(2).sum(dim=(-2, -1)) / truth.pow(2).sum(dim=(-2, -1))).sqrt()


def augment(V, f, u, rng):
    """Rotate and mirror the lattice: the medium is statistically the same, so this is free data."""
    k, flip = int(rng.integers(4)), bool(rng.integers(2))
    V, f, u = (torch.rot90(a, k, (-2, -1)) for a in (V, f, u))
    if flip:
        V, f, u = (torch.flip(a, (-1,)) for a in (V, f, u))
    return V, f, u


def evaluate(net, data, batch=4):
    """Relative error of every (field, source) pair, in the order of the data set."""
    errors = []
    with torch.no_grad():
        for i in range(0, len(data["V"]), batch):
            V, f, u = (data[k][i:i + batch].to(DEVICE) for k in ("V", "f", "u"))
            errors.append(relative_error(net(V, f), u).cpu())
    return torch.cat(errors).numpy()  # (fields, sources)


def by_xi(errors, xi):
    return {int(x): float(np.median(errors[xi == x])) for x in sorted(set(xi))}


def train(kind, epochs=30, width=32, per_step=4):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    train_set, val_set = load("train"), load("val")
    net = build(kind, width).to(DEVICE)
    net.shift.data.fill_(0.6)  # the best uniform medium: m^2 = exp(mean log V + 0.6)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
    steps = epochs * (len(train_set["V"]) // per_step)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3, total_steps=steps + 5, pct_start=0.1)
    OUT.mkdir(exist_ok=True)
    name = f"{kind}_w{width}"
    log, best = [], 1e9
    print(f"{kind}: {count(net)} parameters on {DEVICE}", flush=True)
    for epoch in range(epochs + 1):
        start = time.time()
        if epoch > 0:
            order = rng.permutation(len(train_set["V"]))
            bar = tqdm(range(len(order) // per_step), desc=f"epoch {epoch:2d}/{epochs}")
            for s in bar:
                k = order[s * per_step:(s + 1) * per_step]
                V, f, u = augment(*(train_set[key][k].to(DEVICE) for key in ("V", "f", "u")), rng)
                loss = relative_error(net(V, f), u).pow(2).mean()
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimiser.step()
                schedule.step()
                bar.set_postfix(error=f"{100 * loss.item() ** 0.5:.1f}%")
        errors = evaluate(net, val_set)
        per_xi = by_xi(errors, val_set["xi"])
        mean = float(np.mean(list(per_xi.values())))
        tqdm.write(f"epoch {epoch:2d}  val error {100 * mean:5.2f}%   by screening length: "
                   + "  ".join(f"{x}: {100 * e:.1f}%" for x, e in per_xi.items()) + f"   ({time.time() - start:.0f} s)")
        log.append(dict(epoch=epoch, mean=mean, by_xi=per_xi))
        if mean < best:
            best = mean
            torch.save(net.state_dict(), OUT / f"{name}.pt")
        (OUT / f"{name}_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    train(sys.argv[1], *map(int, sys.argv[2:]))
