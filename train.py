"""Train one model on the potentials of proteins in water.

    python train.py fmm                        any kind listed in schnet.py: local, cut, fmm, direct
    python train.py fmm --epochs 60            kinds can only be compared if they had the same number of epochs
    python train.py fmm --hours 8.5            stop cleanly before the session ends; run the same line again to go on
    python train.py report                     errors of all runs so far on val, large and nucleic
    python train.py report --test              the same with the test set: only once, when all choices are made

Writes results/proteins/<kind>_s<seed>/: best.pt (lowest validation error), last.pt (to continue) and log.csv.

The loss is the mean absolute error of the potential.  The error quoted is the root-mean-square error over the atoms of a
molecule, averaged over the molecules, in kcal/mol/e.
"""

import argparse
import math
import time
from pathlib import Path

import torch

from data import FILE, Molecules, energies
from fmm import random_rotation
from schnet import KINDS, Model, parameters

RESULTS = Path("results/proteins")
WARMUP = 0.05  # share of the training


def schedule(x):
    """Learning rate relative to its peak, at a share x of the training: a short warm-up, then half a cosine."""
    return 0.05 + 0.95 * x / WARMUP if x < WARMUP else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (x - WARMUP) / (1 - WARMUP)))


@torch.no_grad()
def errors(predict, data, split, atoms=10_000):
    """Per molecule of a split: RMSE of the potential (kcal/mol/e), predicted and true solvation energy (kcal/mol)."""
    rows = []
    for b in data.batches(split, atoms):
        phi = predict(b)
        n = torch.bincount(b["batch"])
        square = torch.zeros(len(n), device=phi.device).index_add(0, b["batch"], (phi - b["phi"]) ** 2)
        rows.append(torch.stack([(square / n).sqrt(), energies(b, phi), energies(b, b["phi"])], 1))
    return torch.cat(rows).cpu()


def save(content, file):
    """Write to a temporary file first, so that a killed session cannot leave half a checkpoint."""
    part = file.with_suffix(".part")
    torch.save(content, part)
    part.replace(file)


def train(kind, epochs=60, atoms=5000, rate=1e-3, seed=0, hours=None, file=FILE, results=RESULTS, options=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    begin = time.time()
    data = Molecules(file, device)
    run = dict(kind=kind, epochs=epochs, atoms=atoms, rate=rate, seed=seed, options=options or {})
    torch.manual_seed(seed)
    model = Model(kind, **run["options"]).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-4)
    folder = Path(results) / f"{kind}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    last, log = folder / "last.pt", folder / "log.csv"

    start, best = 0, float("inf")
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        assert state["run"] == run, f"{folder} holds a run with other settings: {state['run']}; move it away first"
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        start, best = state["epoch"], state["best"]
        print(f"continuing {folder} after epoch {start}")
    else:
        log.write_text("epoch,train_mae,val_rmse,rate,seconds\n")
    molecules = len(data.split["train"])
    print(f"{kind}: {parameters(model):,} parameters, {epochs} epochs of {molecules} molecules on {device}")

    for epoch in range(start, epochs):
        clock, total, seen = time.time(), torch.zeros((), device=device), 0
        model.train()
        order = torch.Generator().manual_seed(1000 * seed + epoch)  # the same batches for every kind
        for b in data.batches("train", atoms, order):
            for group in optimiser.param_groups:
                group["lr"] = rate * schedule((epoch + seen / molecules) / epochs)
            # a new orientation each time, so that nothing can be learned from the grid or from the cells of the octree
            b["pos"] = b["pos"] @ random_rotation(order, torch.float32).to(device)
            loss = (model(b) - b["phi"] / data.scale).abs().mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total += loss.detach() * len(b["ids"])
            seen += len(b["ids"])
        fit = float(total) / molecules * data.scale
        assert math.isfinite(fit), f"the loss is no longer a number in epoch {epoch + 1}"
        model.eval()
        val = float(errors(lambda b: model(b) * data.scale, data, "val")[:, 0].mean())
        seconds = time.time() - clock
        if val < best:
            best = val
            save(dict(run=run, model=model.state_dict(), epoch=epoch + 1, val=val), folder / "best.pt")
        save(dict(run=run, model=model.state_dict(), optimiser=optimiser.state_dict(), epoch=epoch + 1, best=best), last)
        with log.open("a") as f:
            f.write(f"{epoch + 1},{fit:.3f},{val:.3f},{optimiser.param_groups[0]['lr']:.3e},{seconds:.1f}\n")
        memory = f", {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB" if device == "cuda" else ""
        print(f"epoch {epoch + 1:3d}  train MAE {fit:6.2f}  val RMSE {val:6.2f}  best {best:6.2f} kcal/mol/e   {seconds:4.0f} s{memory}, "
              f"{(epochs - epoch - 1) * seconds / 3600:.1f} h left", flush=True)
        if hours is not None and epoch + 1 < epochs and (time.time() - begin + 1.2 * seconds) / 3600 > hours:
            print(f"stopping at the time limit; run the same command again to continue from {last}")
            break
    return folder


def report(file=FILE, results=RESULTS, test=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Molecules(file, device)
    runs = [("predict 0", lambda b: torch.zeros_like(b["phi"]))]
    for path in sorted(Path(results).glob("*/best.pt")):
        state = torch.load(path, map_location=device, weights_only=True)
        model = Model(state["run"]["kind"], **state["run"]["options"]).to(device).eval()
        model.load_state_dict(state["model"])
        runs.append((f"{path.parent.name} ({state['epoch']}/{state['run']['epochs']})", lambda b, model=model: model(b) * data.scale))
    splits = [s for s in ("val", "test", "large", "nucleic") if len(data.split[s]) and (test or s != "test")]
    print("RMSE of the potential (kcal/mol/e), mean over molecules | median error of the solvation energy")
    print(f"{'run (best epoch / epochs)':>28s} " + " ".join(f"{s + ' (' + str(len(data.split[s])) + ')':>18s}" for s in splits))
    for name, predict in runs:
        cells = []
        for s in splits:
            e = errors(predict, data, s)
            cells.append(f"{e[:, 0].mean():9.2f} | {((e[:, 1] - e[:, 2]) / e[:, 2]).abs().median():6.1%}")
        print(f"{name:>28s} " + " ".join(f"{c:>18s}" for c in cells), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=KINDS + ("report",))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--file", default=str(FILE))
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.kind == "report":
        report(file=a.file, test=a.test)
    else:
        train(a.kind, epochs=a.epochs, seed=a.seed, hours=a.hours, file=a.file)
