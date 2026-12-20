"""Experiments on the trained models.  Nothing is trained here, and the test sets are never touched.

    python experiments.py --data PATH                        all experiments, on the models in results/molecules
    python experiments.py --data PATH --only reach rules     some of them
    python experiments.py --data PATH --old PATH             also compare with the model trained on proteins only

    reach      does long range matter?      error of models that see 6, 10, 15 A or everything (same network), over all seeds
    truncate   how far must one look?       the trained fmm model, with its long-range sum stopped at R
    multipole  is the FMM accurate?         multipole against direct sum with the same weights, for finer and coarser trees
    cost       is it fast?                  time and memory of the whole model against size, with the fitted exponents
    rules      does it obey the physics?    linear in the charges, symmetric, unchanged by moving, turning and reordering
    where      where does it fail?          error by element, burial, charge, and how much is an offset of a whole molecule
    rounding   what limits the accuracy?    change of the prediction when the atoms are rounded to the solver's grid again
    transfer   new kinds of molecule?       trained on proteins only against trained on DNA and RNA too (needs --old)

Figures, and the printed numbers as experiments.json, go to the results folder.  All but `reach` and `transfer` use the
first seed of fmm and a random sample of --few molecules per set.  Errors: root mean square over the atoms of a
molecule, then the mean over molecules, in kcal/mol/e.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from data import FILE, Molecules
from evaluate import COLOUR, INK, clock, kind_of, load, range_of
from fmm import neighbours, random_rotation
from schnet import cosine_cutoff
from train import RESULTS, errors

SETS = {"val": "proteins", "large": "larger proteins", "nucleic_val": "DNA and RNA"}
SHADE = {"val": "#2a78d6", "large": "#e34948", "nucleic_val": "#1baf7a"}
MARKER = {"val": "o", "large": "s", "nucleic_val": "^"}
ELEMENT = {1: "H", 6: "C", 7: "N", 8: "O", 15: "P", 16: "S"}
ROUNDING = 0.35  # A, the solver's grid


def rms(x):
    return float(x.double().square().mean().sqrt())


def table(title, columns, rows):
    print(f"\n{title}\n{'':26s}" + "".join(f"{c:>17s}" for c in columns))
    for name, values in rows:
        print(f"{name:26s}" + "".join(f"{v if isinstance(v, str) else format(v, '.3g'):>17s}" for v in values), flush=True)


def curves(x, y, xlabel, ylabel, title, file, **axes):
    """One line per set of molecules."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for s, values in y.items():
        ax.plot(x, values, color=SHADE[s], marker=MARKER[s], ms=8, mec="white", mew=1.5, lw=2, label=SETS[s])
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title, **axes)
    ax.legend()
    fig.savefig(file)
    plt.close(fig)


# -- does long range matter? -----------------------------------------------------------------------------------------
def reach(x):
    found, missing = {}, []
    for folder in sorted(x.results.glob("*/best.pt")):
        name = folder.parent.name
        if kind_of(name) not in ("cut", "fmm"):
            continue
        model, state = load(folder.parent, x.device)
        R = float("inf") if kind_of(name) == "fmm" else float(range_of(name) or 15)
        last = torch.load(folder.parent / "last.pt", map_location="cpu", weights_only=True)["epoch"] if (folder.parent / "last.pt").exists() else None
        if last is not None and last < state["run"]["epochs"]:
            missing.append(f"{name} ({last} of {state['run']['epochs']} epochs)")
        found.setdefault(R, []).append([float(errors(lambda b: model(b) * x.data.scale, x.data, s)[:, 0].mean()) for s in SETS])
    if missing:
        print("WARNING, not finished: " + ", ".join(missing))
    ranges = sorted(found)
    names = ["everything (fmm)" if R == float("inf") else f"{R:g} A" for R in ranges]
    mean = np.array([np.mean(found[R], 0) for R in ranges])
    spread = np.array([np.std(found[R], 0, ddof=1) if len(found[R]) > 1 else np.zeros(len(SETS)) for R in ranges])
    table("reach: error of separately trained models (mean over seeds, +- their standard deviation)", SETS.values(),
          [(f"{n}, {len(found[R])} seed(s)", [f"{m:.2f}" + (f" +- {d:.2f}" if len(found[R]) > 1 else "") for m, d in zip(a, b)])
           for n, R, a, b in zip(names, ranges, mean, spread)])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k, s in enumerate(SETS):
        ax.errorbar(range(len(ranges)), mean[:, k], spread[:, k], color=SHADE[s], marker=MARKER[s], ms=8, mec="white", mew=1.5, lw=2,
                    capsize=3, label=SETS[s])
    ax.set(yscale="log", xlabel="how far the model sees", ylabel="error of the potential (kcal/mol/e)",
           title="The same network, seeing further and further")
    ax.set_xticks(range(len(ranges)), names)
    ax.legend()
    fig.savefig(x.results / "5_reach.png")
    plt.close(fig)
    return dict(range=names, seeds=[len(found[R]) for R in ranges], error=mean.tolist(), spread=spread.tolist(), sets=list(SETS))


def truncate(x):
    """The last sum of the model written out pair by pair, so that it can be stopped at any distance."""
    stops = [6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 1000]
    out = {}
    for s in SETS:
        rows = []
        for b in x.sample(s):
            model, g = x.model, x.model.geometry(b)
            h, q, near = model.features(b, g), b["q"], g["near"]
            a = model.pair_weight(h)
            pair = model.pair_distance(near["gaussians"]) * cosine_cutoff(near["r"], model.cutoff)[:, None]
            a_i = torch.zeros_like(a).index_add(0, near["i"], pair * (a * q[:, None])[near["j"]])
            phi = model.self_term(h)[:, 0] * q + (a * a_i).sum(-1)
            w, shells = model.weight(h), torch.zeros(len(q), len(stops), device=x.device)
            edges = torch.tensor(stops[:-1], dtype=b["pos"].dtype, device=x.device)
            for atoms in torch.arange(len(q), device=x.device).split(256):
                r = torch.cdist(b["pos"][atoms], b["pos"])
                R = (model.kernel.radial(r.flatten() ** 2 / 2, 0)[..., 0].reshape(*r.shape, -1) * w[atoms][:, None] * w).sum(-1) * q
                R[torch.arange(len(atoms)), atoms] = 0
                shells[atoms] = torch.zeros(len(atoms), len(stops), device=x.device).scatter_add(1, torch.bucketize(r, edges, right=True), R)
            total = (phi[:, None] + shells.cumsum(1)) * x.data.scale
            rows.append([rms(total[:, k] - b["phi"]) for k in range(len(stops))])
        out[s] = np.mean(rows, 0).tolist()
    table("truncate: error of the trained model when its long-range sum stops at R", SETS.values(),
          [(f"{R} A" if R < 1000 else "everything", [out[s][k] for s in SETS]) for k, R in enumerate(stops)])
    curves(stops[:-1], {s: v[:-1] for s, v in out.items()}, "long-range sum stopped at (Å)", "error of the potential (kcal/mol/e)",
           "How far must the sum go?", x.results / "6_truncate.png", yscale="log")
    return dict(stops=stops, **out)


# -- the multipole method --------------------------------------------------------------------------------------------
def multipole(x):
    exact, _ = load(x.folder, x.device, kind="direct")
    fast, _ = load(x.folder, x.device)
    used, settings = (fast.degree, fast.near_cells), [(0, 2), (1, 2), (2, 2), (3, 2), (4, 2), (2, 1), (2, 3)]
    change = {t: {} for t in settings}
    for s in SETS:
        molecules = [b for b in x.sample(s) if len(b["q"]) < 8000]
        reference = [exact(b) for b in molecules]
        for t in settings:
            fast.degree, fast.near_cells = t
            try:
                change[t][s] = float(np.mean([rms(fast(b) - e) for b, e in zip(molecules, reference)])) * x.data.scale
            except AssertionError:  # cells too small for this kernel
                change[t][s] = float("nan")
    table("multipole: difference from the exact sum, same weights (kcal/mol/e)", SETS.values(),
          [(f"degree {p}, {n} cells near" + (" (used)" if (p, n) == used else ""), [change[p, n][s] for s in SETS]) for p, n in settings])
    degrees = [p for p, n in settings if n == 2]
    curves(degrees, {s: [change[p, 2][s] for p in degrees] for s in SETS}, "degree of the multipoles (2 is used for training)",
           "difference from the exact sum (kcal/mol/e)", "Accuracy of the multipole method", x.results / "7_multipole.png",
           yscale="log", xticks=degrees)
    return {f"degree {p}, near {n}": change[p, n] for p, n in settings}


def cost(x, count=10):
    models = {"fmm": load(x.folder, x.device)[0], "direct": load(x.folder, x.device, kind="direct")[0]}
    everything = torch.cat([x.data.split[s] for s in ("train", "val", "large")])
    order = everything[torch.argsort(x.data.count[everything])]
    n = x.data.count[order].double()
    wanted = torch.logspace(np.log10(float(n[0])), np.log10(float(n[-1])), count, dtype=torch.float64, device=n.device)
    ids, rows = order[torch.unique(torch.stack([(n - w).abs().argmin() for w in wanted]))], []
    for i in ids:
        b = x.data.take(i[None])
        rows.append([len(b["q"])] + [v if v is not None else float("nan") for m in models.values() for v in clock(lambda: m(b), x.device)])
    rows = np.array(rows)
    table(f"cost: one prediction of the whole model on {x.device}", ("fmm, s", "fmm, GB", "direct, s", "direct, GB"), [(f"{int(r[0]):,} atoms", r[1:]) for r in rows])
    exponent = {}
    for name, column in (("fmm", 1), ("direct", 3)):
        ok = (rows[:, 0] > 2000) & np.isfinite(rows[:, column])
        if ok.sum() > 2:
            exponent[name] = float(np.polyfit(np.log(rows[ok, 0]), np.log(rows[ok, column]), 1)[0])
    print("time grows as (atoms)^x above 2,000 atoms, x = " + ",  ".join(f"{k}: {v:.2f}" for k, v in exponent.items()))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, column, text in (("fmm", 1, "multipoles"), ("direct", 3, "direct sum")):
        ax.plot(rows[:, 0], rows[:, column], color=COLOUR[name], lw=2, marker="o", ms=8, mec="white", mew=1.5,
                label=text + (f", time ~ N^{exponent[name]:.2f}" if name in exponent else ""))
    ax.set(xscale="log", yscale="log", xlabel="atoms", ylabel=f"seconds per prediction ({x.device})", title="Cost of the whole model")
    ax.legend()
    fig.savefig(x.results / "8_cost.png")
    plt.close(fig)
    return dict(columns=["atoms", "fmm s", "fmm GB", "direct s", "direct GB"], rows=rows.tolist(), exponent=exponent)


# -- physics ---------------------------------------------------------------------------------------------------------
def rules(x):
    """Change of the prediction, as a share of its size, when it should not change at all.

    Symmetric (reciprocity): the potential at i of a unit charge at j equals that at j of a unit charge at i.  Tested for
    all pairs at once with two random sets of charges: q2 . phi(q1) = q1 . phi(q2)."""
    g, rows = torch.Generator().manual_seed(0), []
    for s in SETS:
        for b in x.sample(s):
            f, phi = (lambda **new: x.model({**b, **new})), x.model(b)
            q1, q2 = torch.randn(2, len(phi), generator=g).to(x.device)
            p1, p2 = f(q=q1), f(q=q2)
            o, Q = torch.randperm(len(phi), generator=g).to(x.device), random_rotation(g, torch.float32).to(x.device)
            rows.append([rms(f(q=2 * b["q"]) - 2 * phi) / rms(2 * phi), rms(f(q=q1 - 3 * q2) - p1 + 3 * p2) / rms(p1 - 3 * p2),
                         float((q2 @ p1 - q1 @ p2).abs() / (p1.norm() * q2.norm())), rms(f(pos=b["pos"] + 10) - phi) / rms(phi),
                         rms(x.model({k: v[o] if k != "ids" else v for k, v in b.items()}) - phi[o]) / rms(phi),
                         rms(f(pos=b["pos"] @ Q) - phi) / rms(phi)])
    names = ("twice the charges, twice the potential", "two sets of charges add up", "symmetric", "moved", "reordered", "turned (*)")
    rows = np.array(rows)
    print(f"\nrules: relative change where there should be none ({len(rows)} molecules)\n{'':42s}{'mean':>10s}{'worst':>10s}")
    for name, column in zip(names, rows.T):
        print(f"{name:42s}{column.mean():10.1e}{column.max():10.1e}")
    print("(*) the cells of the tree do not turn with the molecule; this is the error of the multipole method")
    return {name: dict(mean=float(c.mean()), worst=float(c.max())) for name, c in zip(names, rows.T)}


def where(x):
    out = {}
    for s in SETS:
        error, z, charge, around, offset, local, net = [], [], [], [], [], [], []
        for b in x.sample(s):
            e = x.model(b) * x.data.scale - b["phi"]
            i = neighbours(b["pos"], b["batch"], 10.0)[0]
            error, z, charge, around = error + [e], z + [b["z"]], charge + [b["q"].abs()], around + [torch.bincount(i, minlength=len(e))]
            offset, local, net = offset + [float(e.mean())], local + [float(e.std())], net + [float(b["q"].sum())]
        error, z, charge, around = map(torch.cat, (error, z, charge, around))
        quarters = np.quantile(around.cpu().numpy(), [0, 0.25, 0.5, 0.75, 1])
        out[s] = dict(element={ELEMENT[int(k)]: rms(error[z == k]) for k in torch.unique(z)},
                      burial=[rms(error[(around >= a) & (around <= b)]) for a, b in zip(quarters[:-1], quarters[1:])],
                      charge={f"{a}-{b}": rms(error[(charge >= a) & (charge < b)]) for a, b in ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 3))},
                      offset=float(np.sqrt(np.mean(np.square(offset)))), within=float(np.mean(local)),
                      offsets=offset, net_charge=net)
    print("\nwhere: root-mean-square error over the atoms of each group (kcal/mol/e)")
    for s, o in out.items():
        print(f"  {SETS[s]}\n     element   " + "  ".join(f"{k} {v:.1f}" for k, v in o["element"].items())
              + "\n     burial    " + "  ".join(f"{v:.1f}" for v in o["burial"]) + "   (quarters, from exposed to buried)"
              + "\n     |charge|  " + "  ".join(f"{k}: {v:.1f}" for k, v in o["charge"].items())
              + f"\n     offset of a whole molecule {o['offset']:.2f},  scatter within a molecule {o['within']:.2f}")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for k, (s, o) in enumerate(out.items()):
        style = dict(color=SHADE[s], marker=MARKER[s], ms=8, mec="white", mew=1.5, lw=2, label=SETS[s])
        at = [list(ELEMENT.values()).index(e) for e in o["element"]]
        axes[0].plot(at, list(o["element"].values()), **{**style, "lw": 0})
        axes[1].plot(range(4), o["burial"], **style)
        axes[2].plot(o["net_charge"], o["offsets"], **{**style, "lw": 0})
    axes[0].set(xlabel="element", ylabel="error of the potential (kcal/mol/e)", title="By element", ylim=(0, None))
    axes[0].set_xticks(range(len(ELEMENT)), ELEMENT.values())
    axes[1].set(xlabel="quarter of the atoms", title="By burial", ylim=(0, None))
    axes[1].set_xticks(range(4), ["exposed", "2", "3", "buried"])
    axes[2].axhline(0, color=INK, lw=1)
    axes[2].set(xlabel="net charge of the molecule (e)", ylabel="mean error of the molecule (kcal/mol/e)", title="Offset of whole molecules")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(x.results / "9_where.png")
    plt.close(fig)
    return out


def rounding(x):
    g, out = torch.Generator().manual_seed(0), {}
    for s in SETS:
        rows = []
        for b in x.sample(s):
            phi = x.model(b)
            shake = (torch.rand(b["pos"].shape, generator=g).to(x.device) - 0.5) * ROUNDING
            rows.append([rms(x.model({**b, "pos": b["pos"] + shake}) - phi) * x.data.scale, rms(phi * x.data.scale - b["phi"])])
        out[s] = np.mean(rows, 0).tolist()
    table("rounding: change of the prediction when every coordinate moves by up to 0.175 A", SETS.values(),
          [("change of the prediction", [v[0] for v in out.values()]), ("error of the model", [v[1] for v in out.values()])])
    print("If the two are alike, the rounded positions of the data may well limit the accuracy.  This is an estimate, not a proof:\n"
          "it is the model's own sensitivity, and the true potential may react differently.")
    return out


def transfer(x):
    if x.old is None:
        print("\ntransfer: skipped, give the model trained on proteins only with --old")
        return None
    from schnet import Model

    state = torch.load(x.old, map_location=x.device, weights_only=True)
    old = Model(state["run"]["kind"], **state["run"]["options"]).to(x.device)
    old.load_state_dict(state["model"])
    old.eval()
    phosphorus = {}
    for name, model in (("trained on proteins only", old), ("trained on DNA and RNA too", x.model)):
        found = [float(errors(lambda b: model(b) * x.data.scale, x.data, s)[:, 0].mean()) for s in SETS]
        b = x.data.take(x.data.split["nucleic_val"])
        e, P = torch.cat([model(x.data.take(i[None])) for i in x.data.split["nucleic_val"]]) * x.data.scale - b["phi"], b["z"] == 15
        phosphorus[name] = found + [rms(e[P])]
    table("transfer: error of the potential (kcal/mol/e)", [*SETS.values(), "phosphorus only"], phosphorus.items())
    return phosphorus


EXPERIMENTS = (reach, truncate, multipole, cost, rules, where, rounding, transfer)


class Setup:
    def __init__(self, data, results, old, few):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.data, self.results, self.old, self.few = Molecules(data, self.device), Path(results), old, few
        folders = sorted(f.parent for f in self.results.glob("fmm_s*/best.pt"))
        assert folders, f"no trained fmm model in {results}"
        self.folder = folders[0]
        self.model, _ = load(self.folder, self.device)

    def sample(self, s):
        """The same random molecules for every experiment, one at a time."""
        ids = self.data.split[s]
        for i in ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))[:self.few].to(self.device)]:
            yield self.data.take(i[None])


if __name__ == "__main__":
    names = [f.__name__ for f in EXPERIMENTS]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(FILE), help="path of molecules.pt")
    p.add_argument("--results", default=str(RESULTS), help="folder with the trained models")
    p.add_argument("--old", default=None, help="best.pt of the model trained on proteins only")
    p.add_argument("--few", type=int, default=20, help="molecules per set")
    p.add_argument("--only", nargs="+", choices=names, default=names)
    a = p.parse_args()
    setup = Setup(a.data, a.results, a.old, a.few)
    file = setup.results / "experiments.json"
    done = json.loads(file.read_text()) if file.exists() else {}
    with torch.no_grad():
        for f in EXPERIMENTS:
            if f.__name__ in a.only:
                done[f.__name__] = f(setup)
                file.write_text(json.dumps(done, indent=1))  # after each one, so that a crash loses little
    print(f"\nfigures and {file.name} are in {setup.results}/")
