"""Train and test the reaction-field models.

    python train.py cache                   turn data/samples into tensors (once)
    python train.py train local|tree [epochs] [molecules per step] [width]
    python train.py test local|tree [width]        error on the held-out molecules

local = Generalized Born + near correction.   tree = the same + far field from the octree.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import model
import poisson

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
OUT = Path("results/stage1")


def load_one(path):
    d = np.load(path)
    m = model.prepare(d["x"], d["radii"], d["elements"])
    for key in ("close", "near"):
        m[key] = tuple(a.int() for a in m[key])
    m["q"], m["phi"], m["split"], m["name"] = torch.tensor(d["q"]), torch.tensor(d["phi"]), str(d["split"]), Path(path).stem
    return m


def cache():
    files = sorted(Path("data/samples").glob("*.npz"))
    assert files, "no .npz files in data/samples: check the folder (on Kaggle, the link to the dataset)"
    with Pool(4) as pool:
        data = pool.map(load_one, files, chunksize=8)
    torch.save(data, "data/tensors.pt")
    print(len(data), "molecules")


def longs(m):
    """One molecule on the compute device. Index lists are stored small; torch wants long integers."""
    def move(a):
        if isinstance(a, torch.Tensor):
            return a.to(DEVICE).long() if a.dtype == torch.int32 else a.to(DEVICE)
        if isinstance(a, (list, tuple)):
            return type(a)(move(b) for b in a)
        return a
    return {key: move(value) for key, value in m.items()}


def relative_error(phi, truth):
    return ((phi - truth).pow(2).sum() / truth.pow(2).sum()).sqrt()


def evaluate(net, data):
    """Error of the potential at the atoms, and of the energy, for real charges (set 0) and random sets."""
    rows = []
    with torch.no_grad():
        for m in tqdm(data, desc="evaluating", leave=False):
            m = longs(m)
            phi = net(m, m["q"])
            truth = m["phi"]
            energy = 0.5 * poisson.COULOMB * (m["q"] * phi).sum(dim=1)
            energy_truth = 0.5 * poisson.COULOMB * (m["q"] * truth).sum(dim=1)
            rows.append(dict(
                name=m["name"], atoms=len(m["x"]),
                real=relative_error(phi[0], truth[0]).item(),
                random=relative_error(phi[1:], truth[1:]).item(),
                energy_real=(energy[0] / energy_truth[0] - 1).item(),
            ))
    return rows


def summary(rows):
    return {k: float(np.median([r[k] for r in rows])) if k != "energy_real" else float(np.median(np.abs([r[k] for r in rows])))
            for k in ("real", "random", "energy_real")}


def train(kind, epochs=30, per_step=8, width=32):
    torch.manual_seed(0)
    data = torch.load("data/tensors.pt", weights_only=False)
    split = lambda s: [m for m in data if m["split"] == s]
    train_set, val_set = split("train"), split("val")
    assert len(train_set) >= per_step and epochs > 0, f"{len(data)} molecules, {len(train_set)} for training, {epochs} epochs"
    net = model.ReactionField(far=(kind == "tree"), width=width).to(DEVICE)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3)
    steps = epochs * (len(train_set) // per_step)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=2e-3, total_steps=steps + 10, pct_start=0.1)
    OUT.mkdir(parents=True, exist_ok=True)
    log, best = [], 1e9
    print(f"{kind}: {sum(p.numel() for p in net.parameters())} parameters, {len(train_set)} train / {len(val_set)} val, device {DEVICE}")
    for epoch in range(epochs + 1):
        start = time.time()
        if epoch > 0:
            order = np.random.default_rng(epoch).permutation(len(train_set))
            bar = tqdm(range(len(train_set) // per_step), desc=f"epoch {epoch:2d}/{epochs}")
            for s in bar:
                loss = 0
                for k in order[s * per_step:(s + 1) * per_step]:
                    m = longs(train_set[k])
                    loss = loss + relative_error(net(m, m["q"]), m["phi"]) ** 2 / per_step
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimiser.step()
                schedule.step()
                bar.set_postfix(error=f"{100 * loss.item() ** 0.5:.2f}%")
        val = summary(evaluate(net, val_set))
        log.append(dict(epoch=epoch, **val))
        tqdm.write(f"epoch {epoch:2d}  val error real charges {100 * val['real']:.2f}%  random {100 * val['random']:.2f}%  "
              f"energy {100 * val['energy_real']:.2f}%  ({time.time() - start:.0f} s)")
        if val["random"] < best:
            best = val["random"]
            torch.save(net.state_dict(), OUT / f"{kind}_w{width}.pt")
        (OUT / f"{kind}_w{width}_log.json").write_text(json.dumps(log, indent=1))


def test(kind, width=32):
    data = torch.load("data/tensors.pt", weights_only=False)
    net = model.ReactionField(far=(kind == "tree"), width=width).to(DEVICE)
    test_set = [m for m in data if m["split"] == "test"]
    start = summary(evaluate(net, test_set))  # untrained = plain Generalized Born with OBC radii
    net.load_state_dict(torch.load(OUT / f"{kind}_w{width}.pt", map_location=DEVICE), strict=False)
    rows = evaluate(net, test_set)
    result = dict(kind=kind, width=width, molecules=len(rows), generalized_born=start, trained=summary(rows), per_molecule=rows)
    (OUT / f"{kind}_w{width}_test.json").write_text(json.dumps(result, indent=1))
    print(kind, "Generalized Born", start)
    print(kind, "trained         ", result["trained"])


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "cache":
        cache()
    elif command == "train":
        train(sys.argv[2], *map(int, sys.argv[3:]))
    else:
        test(sys.argv[2], *map(int, sys.argv[3:]))
