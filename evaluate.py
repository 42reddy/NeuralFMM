"""Compare the trained models with each other and with Generalized Born.

    python evaluate.py            everything except the test set: use this while still making choices
    python evaluate.py --test     with the test set: once, when all choices are made

    table 1   error of the potential on every split
    table 2   error of the solvation energy on every split
    table 3   every model against the better Generalized Born recipe, on the same molecules
    table 4   error by size of the protein
    table 5   what the multipole approximation costs in accuracy: the same weights with the direct sum
    table 6   what it saves: time and memory for real molecules of increasing size

Figures and errors.npz go to the results folder.  Error of the potential: root mean square over the atoms of a molecule,
then the mean over molecules, in kcal/mol/e.  The intervals cover the choice of molecules only, not the luck of one
training run; that takes several seeds.
"""

import argparse
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gb
from data import FILE, Molecules
from fmm import RadialKernel, Tree, direct, fmm
from schnet import KINDS, Model, parameters
from train import RESULTS, errors

NAMES = {"local": "local (6 Å)", "cut": "cut (15 Å)", "fmm": "multipoles", "direct": "direct sum", "HCT": "Gen. Born (HCT)",
         "OBC": "Gen. Born (OBC)", "zero": "predict 0"}
COLOUR = {"local": "#257de0", "fmm": "#f47230", "cut": "#00b894", "HCT": "#f2a600", "OBC": "#ee7fac", "direct": "#008a17"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SIZES = ((0, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 10 ** 9))
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def range_of(name):
    """'10' for a run called cut10_s0; nothing for the other names."""
    first = name.rsplit("_s", 1)[0]
    return first[3:] if first.startswith("cut") else ""


def kind_of(name):
    return "cut" if range_of(name) else name.rsplit("_s", 1)[0]


def label(name):
    seed = name.rsplit("_s", 1)[1] if "_s" in name else "0"
    reach = range_of(name)
    return (f"cut ({reach} Å)" if reach else NAMES[kind_of(name)]) + (f", seed {seed}" if seed != "0" else "")


def load(folder, device, kind=None):
    state = torch.load(folder / "best.pt", map_location=device, weights_only=True)
    model = Model(kind or state["run"]["kind"], **state["run"]["options"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state


# -- tables ----------------------------------------------------------------------------------------------------------
def energy_error(e):
    """Predicted minus true solvation energy, as a share of the true one."""
    return (e[:, 1] - e[:, 2]) / np.abs(e[:, 2])


def show(title, rows, columns, cell):
    print(f"\n{title}\n{'':20s} " + " ".join(f"{c:>18s}" for c in columns))
    for name in rows:
        print(f"{label(name):20s} " + " ".join(f"{cell(name, c):>18s}" for c in columns))


def paired(a, b, repeats=5000):
    """Mean of a - b over the same molecules, its 95% interval, and the share of molecules where a is smaller."""
    d = a - b
    samples = d[np.random.default_rng(0).integers(0, len(d), (repeats, len(d)))].mean(1)
    return d.mean(), *np.quantile(samples, [0.025, 0.975]), (d < 0).mean()


def against_born(error, splits):
    print("\nError of the potential, model minus Generalized Born (95% interval), and the share of molecules where the model is better")
    print("Below zero the model wins.  Each split uses the recipe that does better there.")
    for s in splits:
        best = min(gb.RECIPES, key=lambda r: error[r][s][:, 0].mean())
        for name in error:
            if name != "zero" and name not in gb.RECIPES:
                mean, low, high, share = paired(error[name][s][:, 0], error[best][s][:, 0])
                verdict = "better" if high < 0 else "worse" if low > 0 else "no clear difference"
                print(f"  {s:>12s}  {label(name):18s} against {best}:  {mean:8.2f} ({low:.2f} to {high:.2f})   {share:4.0%}   {verdict}")


@torch.no_grad()
def approximation(folders, data, splits):
    """Replace the multipole sums in the trained model by direct sums and compare the predictions."""
    print("\nMultipole model: change of the prediction when every sum is done directly with the same weights")
    for name, folder in folders.items():
        if kind_of(name) != "fmm":
            continue
        (fast, _), (exact, _) = load(folder, data.device), load(folder, data.device, kind="direct")
        for s in splits:
            change, size = [], []
            for i in data.split[s][:20]:  # one at a time: the direct sum is expensive
                b = data.take(i[None])
                change.append(float((fast(b) - exact(b)).square().mean().sqrt()) * data.scale)
            print(f"  {label(name)}, {s}: {np.mean(change):.2f} kcal/mol/e (mean over {len(change)} molecules)")


def clock(work, device, repeats=3):
    """Best time in seconds and peak memory in GB; None if it does not fit."""
    best = float("inf")
    try:
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        for _ in range(repeats):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            work()
            if device == "cuda":
                torch.cuda.synchronize()
            best = min(best, time.perf_counter() - start)
    except torch.cuda.OutOfMemoryError:
        return None, None
    return best, torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else float("nan")


@torch.no_grad()
def cost(data, count=8):
    """One long-range sum (32 channels, building the tree included) over real molecules from small to large."""
    everything = torch.cat([data.split[s] for s in ("train", "val", "large")])
    order = everything[torch.argsort(data.count[everything])]
    n = data.count[order].double()
    wanted = torch.logspace(np.log10(float(n[0])), np.log10(float(n[-1])), count, dtype=torch.float64, device=n.device)
    ids = order[torch.unique(torch.stack([(n - w).abs().argmin() for w in wanted]))]
    torch.manual_seed(0)
    kernel, rows = RadialKernel(32, on=3.0).float().to(data.device), []
    print(f"\nTime of one long-range sum on {data.device} (32 channels, best of 3)")
    print(f"{'atoms':>8s} {'multipoles':>18s} {'direct sum':>18s} {'ratio':>7s}")
    for i in ids:
        b = data.take(i[None])
        q = b["q"][:, None] * torch.ones(1, 32, device=data.device)
        times = [clock(work, data.device) for work in (
            lambda: fmm(Tree(b["pos"], b["batch"]), b["pos"], kernel, q, field=False),
            lambda: direct(b["pos"], b["batch"], kernel, q, field=False))]
        text = [f"{t:8.4f} s" + (f" {m:4.1f} GB" if m == m else "") if t else "out of memory" for t, m in times]
        seconds = [t or float("nan") for t, _ in times]
        rows.append((len(q), *seconds))
        print(f"{len(q):8d} {text[0]:>18s} {text[1]:>18s} {seconds[1] / seconds[0]:6.1f}x")
    return np.array(rows)


# -- figures ---------------------------------------------------------------------------------------------------------
def figure_training(folders, error, out):
    logs = {name: np.atleast_1d(np.genfromtxt(folder / "log.csv", delimiter=",", names=True)) for name, folder in folders.items()}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, column, split, title in zip(axes, ("val_rmse", "nucleic_rmse"), ("val", "nucleic_val"), ("proteins", "DNA and RNA")):
        for name, log in logs.items():
            if column in log.dtype.names:
                ax.plot(log["epoch"], log[column], color=COLOUR[kind_of(name)], lw=2, label=label(name))
        for r in gb.RECIPES:
            ax.axhline(error[r][split][:, 0].mean(), color=COLOUR[r], lw=1.5, ls="--", label=label(r))
        ax.set(yscale="log", xlabel="epoch", title=f"Validation error during training: {title}")
    axes[0].set_ylabel("error of the potential (kcal/mol/e)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(out / "1_training.png")
    plt.close(fig)


def figure_size(error, atoms, splits, out):
    """One dot per protein and the mean of each size group."""
    n = np.concatenate([atoms[s] for s in splits])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name in error:
        if name == "zero":
            continue
        e = np.concatenate([error[name][s][:, 0] for s in splits])
        groups = [(n > a) & (n <= b) for a, b in SIZES]
        ax.scatter(n, e, s=8, color=COLOUR[kind_of(name)], alpha=0.25, lw=0)
        ax.plot([n[g].mean() for g in groups if g.any()], [e[g].mean() for g in groups if g.any()], color=COLOUR[kind_of(name)],
                lw=2, marker="o", ms=8, mec="white", mew=1.5, ls="--" if name in gb.RECIPES else "-", label=label(name))
    from data import LARGE
    ax.axvline(LARGE, color=MUTED, lw=1)
    ax.text(LARGE * 1.02, 0.98, "never trained on\nlarger proteins", color=MUTED, transform=ax.get_xaxis_transform(), va="top", fontsize=9)
    ax.set(yscale="log", xlabel="atoms in the protein", ylabel="error of the potential (kcal/mol/e)",
           title=f"Error by size ({', '.join(splits)})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(out / "2_error_by_size.png")
    plt.close(fig)


@torch.no_grad()
def figure_kernel(name, model, data, split, out, pairs=200_000):
    """The learned interaction between atoms of real proteins, times the distance, against its known far limit."""
    generator, r_all, learned, born = torch.Generator().manual_seed(0), [], [], []
    ids = data.split[split][:20]
    for i in ids:
        b = data.take(i[None])
        n = len(b["q"])
        a, c = torch.randint(0, n, (2, pairs // len(ids)), generator=generator).to(data.device)
        r = (b["pos"][a] - b["pos"][c]).norm(dim=1)
        a, c, r = a[r > 6], c[r > 6], r[r > 6]  # nearer pairs also have the local term
        w = model.weight(model.features(b, model.geometry(b)))
        learned.append((w[a] * model.kernel(r) * w[c]).sum(1) * data.scale * r)
        B = gb.born_radii(b["pos"].double(), b["z"], b["radius"].double(), "OBC").to(r)
        BB = B[a] * B[c]
        born.append(-gb.K * r / torch.sqrt(r ** 2 + BB * torch.exp(-r ** 2 / (4 * BB))))
        r_all.append(r)
    r, learned, born = (torch.cat(x).cpu().numpy() for x in (r_all, learned, born))
    edges = np.arange(6, min(60, np.quantile(r, 0.995)), 2.0)
    centre = (edges[1:] + edges[:-1]) / 2
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for values, kind, text in ((learned, "fmm", "learned"), (born, "OBC", "Gen. Born (OBC)")):
        q = np.array([np.quantile(values[(r >= a) & (r < b)], [0.1, 0.5, 0.9]) for a, b in zip(edges[:-1], edges[1:])])
        ax.fill_between(centre, q[:, 0], q[:, 2], color=COLOUR[kind], alpha=0.18, lw=0)
        ax.plot(centre, q[:, 1], color=COLOUR[kind], lw=2, label=f"{text}: median, and 80% of the pairs")
    ax.axhline(-gb.K, color=INK, lw=1.2, ls="--", label=f"known far limit, {-gb.K:.0f}")
    ax.set(xlabel="distance between two atoms (Å)", ylabel="interaction × distance (kcal Å/mol/e²)",
           title=f"What the model learned about the long range ({split})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(out / f"3_learned_interaction_{name}.png")
    plt.close(fig)
    print(f"\nlearned interaction x distance beyond 20 A, {label(name)}: median {np.median(learned[r > 20]):.0f}; known far limit {-gb.K:.0f}")


def figure_cost(rows, device, out):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for column, kind in ((1, "fmm"), (2, "direct")):
        ok = np.isfinite(rows[:, column])
        ax.plot(rows[ok, 0], rows[ok, column], color=COLOUR[kind], lw=2, marker="o", ms=8, mec="white", mew=1.5, label=NAMES[kind])
    ax.set(xscale="log", yscale="log", xlabel="atoms in the molecule", ylabel=f"seconds per sum ({device})", title="Cost of one long-range sum")
    ax.legend()
    fig.savefig(out / "4_cost.png")
    plt.close(fig)


# -- everything ------------------------------------------------------------------------------------------------------
def evaluate(file=FILE, results=RESULTS, test=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = Path(results)
    found = {f.parent.name: f.parent for f in results.glob("*/best.pt")}
    folders = {n: found[n] for n in sorted(found, key=lambda n: (KINDS.index(kind_of(n)), n))}
    assert folders, f"no trained models in {results}"
    data = Molecules(file, device)
    splits = [s for s in ("val", "test", "large", "nucleic_val", "nucleic_test") if len(data.split[s]) and (test or not s.endswith("test"))]
    models = {name: load(folder, device) for name, folder in folders.items()}

    print("run                  parameters  best epoch")
    for name, (model, state) in models.items():
        print(f"{label(name):20s} {parameters(model):10,d}  {state['epoch']} of {state['run']['epochs']}")
    if len({str({**state["run"], "kind": 0, "seed": 0, "options": 0}) for _, state in models.values()}) > 1:
        print("WARNING: these models were trained with different settings; do not compare them")
    for name, folder in folders.items():
        done = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)["epoch"]
        if done < models[name][1]["run"]["epochs"]:
            print(f"WARNING: {name} has only finished {done} of {models[name][1]['run']['epochs']} epochs")

    predict = {"zero": lambda b: torch.zeros_like(b["phi"])}
    predict.update({r: lambda b, r=r: gb.potential(b, r) for r in gb.RECIPES})
    predict.update({name: lambda b, model=model: model(b) * data.scale for name, (model, _) in models.items()})
    error = {name: {s: errors(f, data, s).numpy() for s in splits} for name, f in predict.items()}

    columns = [f"{s} ({len(data.split[s])})" for s in splits]
    of = dict(zip(columns, splits))
    show("Error of the potential (kcal/mol/e)", error, columns, lambda n, c: f"{error[n][of[c]][:, 0].mean():.2f}")
    show("Error of the solvation energy: median, and mean absolute error in kcal/mol", error, columns,
         lambda n, c: f"{np.median(np.abs(energy_error(error[n][of[c]]))):.1%} | "
                      f"{np.abs(error[n][of[c]][:, 1] - error[n][of[c]][:, 2]).mean():.0f}")
    against_born(error, splits)

    proteins = [s for s in splits if not s.startswith("nucleic")]
    atoms = {s: data.count[data.split[s]].cpu().numpy() for s in splits}
    n = np.concatenate([atoms[s] for s in proteins])
    groups = {(f"{a}-{b}" if b < 10 ** 9 else f"> {a}") + f" ({((n > a) & (n <= b)).sum()})": (n > a) & (n <= b) for a, b in SIZES}
    show(f"Error of the potential by number of atoms ({', '.join(proteins)})", error, [g for g in groups if groups[g].any()],
         lambda name, g: f"{np.concatenate([error[name][s][:, 0] for s in proteins])[groups[g]].mean():.2f}")
    approximation(folders, data, splits)
    rows = cost(data)

    figure_training(folders, error, results)
    figure_size(error, atoms, proteins, results)
    for name, (model, _) in models.items():
        if kind_of(name) in ("fmm", "direct"):
            figure_kernel(name, model, data, "large" if "large" in splits else "val", results)
    figure_cost(rows, device, results)
    np.savez(results / "errors.npz", **{f"{name}/{s}": e for name, each in error.items() for s, e in each.items()},
             **{f"atoms/{s}": a for s, a in atoms.items()})
    print(f"\nfigures and errors.npz are in {results}/   (errors.npz: RMSE, predicted energy, true energy per molecule)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(FILE), help="path of molecules.pt")
    p.add_argument("--results", default=str(RESULTS), help="folder with the trained models")
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    evaluate(a.data, a.results, test=a.test)
