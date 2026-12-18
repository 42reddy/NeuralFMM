"""Train one model on the 128 x 128 media.

    python train.py local     [epochs] [width]     uniform medium + learned near field, window 25 x 25 (reach 12), no far field
    python train.py local5    [epochs] [width]     the same with reach 5 (any reach: local<reach>)
    python train.py dressed   [epochs] [width]     near field + far field where only the dressing is learned (Coulomb transfer)
    python train.py tree      [epochs] [width]     + learned transfer between cells
    python train.py fno       [epochs] [width]     Fourier neural operator with about the same number of parameters
    python train.py fno_large [epochs] [width]     Fourier neural operator of the usual size (width 32, 12 modes, ~2.4M parameters)

Every model but fno_large is matched to the parameter count of tree (by widening its hidden layers).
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
KINDS = ["local", "dressed", "tree", "fno", "fno_large"]


def count(net):
    return sum(p.numel() for p in net.parameters())


def build(kind, width=32):
    """tree as it is; the others widened until their parameter count reaches tree's (fno_large: the usual size)."""
    if kind == "fno_large":
        return model.FNO(width=32, modes=12)
    target = count(model.FMM("tree", width=width, hidden=width))
    if kind == "fno":
        size = 4
        while count(model.FNO(width=size + 1, modes=6)) <= target:
            size += 1
        return model.FNO(width=size, modes=6)
    reach = int(kind[5:]) if kind.startswith("local") and kind[5:] else 12
    make = lambda hidden: model.FMM(kind[:5] if kind.startswith("local") else kind, width=width, hidden=hidden, reach=reach)
    hidden = width
    while kind != "tree" and count(make(hidden + 1)) <= target:
        hidden += 1
    return make(hidden)


def load(name):
    d = np.load(f"data/{name}.npz")
    return dict(eps=torch.tensor(d["eps"]), rho=torch.tensor(d["rho"]), phi=torch.tensor(d["phi"]),
                beta=d["beta"], sigma=d["sigma"], columns=int(d["columns"]))


def relative_error(prediction, truth):
    """One number per medium and charge set: ||phi_pred - phi|| / ||phi||."""
    return ((prediction - truth).pow(2).sum(dim=(-2, -1)) / truth.pow(2).sum(dim=(-2, -1))).sqrt()


def augment(eps, rho, phi, rng):
    """Rotate and mirror the lattice: the equation and the statistics of the medium do not change, so this is free data."""
    k, flip = int(rng.integers(4)), bool(rng.integers(2))
    eps, rho, phi = (torch.rot90(a, k, (-2, -1)) for a in (eps, rho, phi))
    if flip:
        eps, rho, phi = (torch.flip(a, (-1,)) for a in (eps, rho, phi))
    return eps, rho, phi


def evaluate(net, data, batch=4):
    """Relative error of every (medium, charge set), in the order of the data set: (media, sets)."""
    errors = []
    with torch.no_grad():
        for i in range(0, len(data["eps"]), batch):
            eps, rho, phi = (data[k][i:i + batch].to(DEVICE) for k in ("eps", "rho", "phi"))
            errors.append(relative_error(net(eps, rho), phi).cpu())
    return torch.cat(errors).numpy()


def groups(data):
    """The (sigma, beta) settings of a data set, in order."""
    return sorted(set(zip(data["sigma"].tolist(), data["beta"].tolist())))


def by_group(errors, data, sets=slice(0, 4)):
    """Median error over media for each (sigma, beta), charge sets only (not the Green's-function columns)."""
    per_medium = errors[:, sets].mean(axis=1)
    return {f"s{s:g}_b{b:g}": float(np.median(per_medium[(data["sigma"] == s) & (data["beta"] == b)])) for s, b in groups(data)}


def train(kind, epochs=30, width=32, per_step=4):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    train_set, val_set = load("train"), load("val")
    net = build(kind, width).to(DEVICE)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
    steps = epochs * (len(train_set["eps"]) // per_step)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3, total_steps=steps + 5, pct_start=0.1)
    OUT.mkdir(exist_ok=True)
    name = f"{kind}_w{width}"
    log, best = [], 1e9
    print(f"{kind}: {count(net)} parameters on {DEVICE}, {len(train_set['eps'])} training media", flush=True)
    for epoch in range(epochs + 1):
        start = time.time()
        if epoch > 0:
            net.train()
            order = rng.permutation(len(train_set["eps"]))
            bar = tqdm(range(len(order) // per_step), desc=f"epoch {epoch:2d}/{epochs}")
            for s in bar:
                k = order[s * per_step:(s + 1) * per_step]
                eps, rho, phi = augment(*(train_set[key][k].to(DEVICE) for key in ("eps", "rho", "phi")), rng)
                loss = relative_error(net(eps, rho), phi).pow(2).mean()
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimiser.step()
                schedule.step()
                bar.set_postfix(error=f"{100 * loss.item() ** 0.5:.1f}%")
        net.eval()
        per_group = by_group(evaluate(net, val_set), val_set)
        mean = float(np.mean(list(per_group.values())))
        tqdm.write(f"epoch {epoch:2d}  val error {100 * mean:5.2f}%   " + "  ".join(f"{g}: {100 * e:.1f}%" for g, e in per_group.items())
                   + f"   ({time.time() - start:.0f} s)")
        log.append(dict(epoch=epoch, mean=mean, by_group=per_group))
        if mean < best:
            best = mean
            torch.save(net.state_dict(), OUT / f"{name}.pt")
        (OUT / f"{name}_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    train(sys.argv[1], *map(int, sys.argv[2:]))
