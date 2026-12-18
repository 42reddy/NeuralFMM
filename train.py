"""Train one model on 128 x 128 suspensions, plus a few 256 x 256 ones so that every tree level up to 64 sees data.

    python train.py local     [epochs] [width]     Einstein fluid + learned near field, window 25 x 25 (reach 12), no far field
    python train.py local5    [epochs] [width]     the same with reach 5 (any reach: local<reach>)
    python train.py dressed   [epochs] [width]     near field + far field where only the dressing is learned (Stokeslet transfer)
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

import medium
import model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path("results")
KINDS = ["local", "dressed", "tree", "fno", "fno_large"]
BATCH = {128: 4, 256: 1}  # suspensions per step, by lattice size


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
    d = np.load(medium.DATA / f"{name}.npz")
    return dict(mu=torch.tensor(d["mu"]), force=torch.tensor(d["force"]), velocity=torch.tensor(d["velocity"]),
                radius=d["radius"], fraction=d["fraction"], columns=int(d["columns"]))


def relative_error(prediction, truth):
    """One number per suspension and force set: ||u_pred - u|| / ||u|| over both components and all sites."""
    return ((prediction - truth).pow(2).sum(dim=(-3, -2, -1)) / truth.pow(2).sum(dim=(-3, -2, -1))).sqrt()


def augment(mu, f, u, rng):
    """One of the 8 symmetries of the square lattice: the equations and the statistics of the suspension do not change,
    so this is free data.  medium.transform moves the staggered faces correctly (checked in medium.py check)."""
    swap, flip_x, flip_y = (bool(rng.integers(2)) for _ in range(3))
    mu_t, f = medium.transform(mu, f, swap, flip_x, flip_y)
    _, u = medium.transform(mu, u, swap, flip_x, flip_y)
    return mu_t, f, u


def evaluate(net, data, batch=4):
    """Relative error of every (suspension, force set), in the order of the data set: (suspensions, sets)."""
    errors = []
    with torch.no_grad():
        for i in range(0, len(data["mu"]), batch):
            mu, f, u = (data[k][i:i + batch].to(DEVICE) for k in ("mu", "force", "velocity"))
            errors.append(relative_error(net(mu, f), u).cpu())
    return torch.cat(errors).numpy()


def groups(data):
    """The (fraction, radius) settings of a data set, in order."""
    return sorted(set(zip(data["fraction"].tolist(), data["radius"].tolist())))


def key(fraction, radius):
    return f"phi{fraction:g}_R{radius:g}"


def by_group(errors, data, sets=slice(0, 4)):
    """Median error over suspensions for each (phi, R), force sets only (not the Green's-function columns)."""
    per = errors[:, sets].mean(axis=1)
    return {key(p, r): float(np.median(per[(data["fraction"] == p) & (data["radius"] == r)])) for p, r in groups(data)}


def train(kind, epochs=30, width=32):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    sets = {name: load(name) for name in ("train", "train256") if (medium.DATA / f"{name}.npz").exists()}
    val_set = load("val")
    net = build(kind, width).to(DEVICE)

    def batches():
        """Every training suspension once, in random order, in steps of BATCH[L] suspensions of one size."""
        out = []
        for name, d in sets.items():
            per = BATCH[d["mu"].shape[-1]]
            order = rng.permutation(len(d["mu"]))
            out += [(name, order[k:k + per]) for k in range(0, len(order) - per + 1, per)]
        return [out[k] for k in rng.permutation(len(out))]

    steps_per_epoch = len(batches())
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3, total_steps=epochs * steps_per_epoch + 5, pct_start=0.1)
    OUT.mkdir(exist_ok=True)
    name = f"{kind}_w{width}"
    log, best = [], 1e9
    sizes = ", ".join(f"{len(d['mu'])} at {d['mu'].shape[-1]}" for d in sets.values())
    print(f"{kind}: {count(net)} parameters on {DEVICE}, training suspensions: {sizes}", flush=True)
    for epoch in range(epochs + 1):
        start = time.time()
        if epoch > 0:
            net.train()
            bar = tqdm(batches(), desc=f"epoch {epoch:2d}/{epochs}")
            for set_name, k in bar:
                d = sets[set_name]
                mu, f, u = augment(*(d[key_][k].to(DEVICE) for key_ in ("mu", "force", "velocity")), rng)
                loss = relative_error(net(mu, f), u).pow(2).mean()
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
