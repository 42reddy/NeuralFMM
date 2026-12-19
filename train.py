"""Train one model on the potentials of proteins, DNA and RNA in water.

    python train.py fmm                        any kind listed in schnet.py: local, cut, fmm, direct
    python train.py fmm --data path/to/molecules.pt
    python train.py fmm --epochs 60            kinds can only be compared if they had the same number of epochs
    python train.py cut --reach 10             cut with another range than 15 A
    python train.py fmm --hours 8.5            stop cleanly before the session ends; run the same line again to go on

Writes results/molecules/<kind>_s<seed>/: best.pt (lowest validation error), last.pt (to continue) and log.csv.

The loss is the mean absolute error of the potential.  The error quoted is the root-mean-square error over the atoms of a
molecule, averaged over the molecules, in kcal/mol/e.  best.pt is chosen by the average over all validation molecules.
"""

import argparse
import math
import time
from pathlib import Path

import torch

from data import FILE, Molecules, energies
from fmm import random_rotation
from schnet import KINDS, Model, parameters

RESULTS = Path("results/molecules")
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


def train(kind, epochs=60, atoms=5000, rate=1e-3, seed=0, hours=None, file=FILE, results=RESULTS, options=None, reach=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    begin = time.time()
    data = Molecules(file, device)
    options = dict(options or {})
    if reach is not None:
        assert kind == "cut", "only the cut model has a range to choose"
        options["reach"] = float(reach)
    run = dict(kind=kind, epochs=epochs, atoms=atoms, rate=rate, seed=seed, options=options, molecules=len(data.split["train"]))
    torch.manual_seed(seed)
    model = Model(kind, **run["options"]).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-4)
    folder = Path(results) / f"{kind}{'' if reach is None else format(reach, 'g')}_s{seed}"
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
        log.write_text("epoch,train_mae,val_rmse,nucleic_rmse,rate,seconds\n")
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
        parts = [errors(lambda b: model(b) * data.scale, data, s)[:, 0] for s in ("val", "nucleic_val")]
        protein, nucleic, val = (float(e.mean()) for e in (*parts, torch.cat(parts)))
        seconds = time.time() - clock
        if val < best:
            best = val
            save(dict(run=run, model=model.state_dict(), epoch=epoch + 1, val=val), folder / "best.pt")
        save(dict(run=run, model=model.state_dict(), optimiser=optimiser.state_dict(), epoch=epoch + 1, best=best), last)
        with log.open("a") as f:
            f.write(f"{epoch + 1},{fit:.3f},{protein:.3f},{nucleic:.3f},{optimiser.param_groups[0]['lr']:.3e},{seconds:.1f}\n")
        memory = f", {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB" if device == "cuda" else ""
        print(f"epoch {epoch + 1:3d}  train MAE {fit:6.2f}  val RMSE proteins {protein:6.2f}  DNA/RNA {nucleic:6.2f}  best {best:6.2f} kcal/mol/e   {seconds:4.0f} s{memory}, "
              f"{(epochs - epoch - 1) * seconds / 3600:.1f} h left", flush=True)
        if hours is not None and epoch + 1 < epochs and (time.time() - begin + 1.2 * seconds) / 3600 > hours:
            print(f"stopping at the time limit; run the same command again to continue from {last}")
            break
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=KINDS)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--reach", type=float, default=None, help="range of the cut model in A, if not 15")
    p.add_argument("--data", default=str(FILE), help="path of molecules.pt")
    a = p.parse_args()
    train(a.kind, epochs=a.epochs, seed=a.seed, hours=a.hours, file=a.data, reach=a.reach)
