"""Test-set evaluation: numbers and figures.

    python evaluate.py local:64 tree:32

Each argument is  kind:width  of a trained model in results/stage1/.  The first one is the model we commit to;
the others are shown beside it.  Plain Generalized Born (OBC radii, nothing learned) is always the reference.
Potentials are in kcal/mol per unit charge, energies in kcal/mol.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import model
import poisson
import train

OUT = train.OUT
FIG = OUT / "figures"
COLOURS = {"Generalized Born": "#6b6b6b", "local": "#2a6fb0", "tree": "#d9822b"}
K = poisson.COULOMB  # 1/Angstrom -> kcal/mol per unit charge


def predict(net, data):
    """Potentials (sets, atoms) in kcal/mol per unit charge, one array per molecule."""
    out = []
    with torch.no_grad():
        for m in data:
            m = train.longs(m)
            out.append(K * net(m, m["q"]).cpu().numpy())
    return out


def load(spec):
    kind, width = spec.split(":")
    net = model.ReactionField(far=(kind == "tree"), width=int(width)).to(train.DEVICE)
    net.load_state_dict(torch.load(OUT / f"{kind}_w{width}.pt", map_location=train.DEVICE), strict=False)
    return f"{kind} (width {width})", kind, net


def median_ci(values, rng, n=2000):
    values = np.asarray(values)
    boot = np.median(values[rng.integers(0, len(values), (n, len(values)))], axis=1)
    return float(np.median(values)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def running_median(x, y, bins=8):
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    mid, med = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (x >= a) & (x <= b)
        mid.append(np.median(x[k]))
        med.append(np.median(y[k]))
    return mid, med


def asymmetry(net, m):
    """Is the response symmetric?  R_ij should equal R_ji.  Unit charges on every atom give R."""
    m = train.longs(m)
    with torch.no_grad():
        R = net(m, torch.eye(len(m["x"]), device=train.DEVICE)).cpu().numpy().T
    return float(np.linalg.norm(R - R.T) / np.linalg.norm(R))


def main(specs):
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    data = [m for m in torch.load("data/tensors.pt", weights_only=False) if m["split"] == "test"]
    truth = [K * m["phi"].numpy() for m in data]
    charges = [m["q"].numpy() for m in data]
    atoms = np.array([len(m["x"]) for m in data])

    models = {"Generalized Born": ("Generalized Born", model.ReactionField(far=False).to(train.DEVICE))}
    for spec in specs:
        label, kind, net = load(spec)
        models[kind if kind not in models else label] = (label, net)
    names = list(models)
    pred = {n: predict(models[n][1], data) for n in names}

    # ---- numbers -------------------------------------------------------------------------------------------
    table = {}
    for n in names:
        rel = lambda sets: np.array([np.linalg.norm(p[sets] - t[sets]) / np.linalg.norm(t[sets]) for p, t in zip(pred[n], truth)])
        real, rand = rel([0]), rel(slice(1, None))
        error = np.concatenate([(p - t)[0] for p, t in zip(pred[n], truth)])
        energy = np.array([0.5 * (q * p).sum(axis=1) for q, p in zip(charges, pred[n])])  # (molecules, sets)
        energy_pb = np.array([0.5 * (q * t).sum(axis=1) for q, t in zip(charges, truth)])
        table[n] = dict(
            label=models[n][0],
            potential_error_real_charges=median_ci(real, rng), potential_error_random_charges=median_ci(rand, rng),
            potential_error_worst_decile=float(np.percentile(real, 90)),
            potential_rmse_kcal_per_mol_per_e=float(np.sqrt((error**2).mean())),
            energy_error_percent=median_ci(100 * np.abs(energy[:, 0] / energy_pb[:, 0] - 1), rng),
            energy_mae_kcal_per_mol=float(np.abs(energy[:, 0] - energy_pb[:, 0]).mean()),
            energy_difference_rmse=float(np.sqrt((((energy[:, 1:] - energy[:, :1]) - (energy_pb[:, 1:] - energy_pb[:, :1])) ** 2).mean())),
            per_molecule_real=real, energy=energy)
        table[n]["energy_pb"] = energy_pb

    # paired comparison of the first trained model with each other model, molecule by molecule
    first = names[1]
    paired = {}
    for n in names:
        if n == first:
            continue
        diff = table[n]["per_molecule_real"] - table[first]["per_molecule_real"]
        paired[f"{n} minus {first}"] = median_ci(diff, rng) + (float((diff > 0).mean()),)

    # reciprocity: is R symmetric?  (only small molecules, one solve per atom of the forward pass)
    small = [k for k in np.argsort(atoms) if atoms[k] <= 400][-4:]
    for n in names[1:]:
        table[n]["asymmetry"] = float(np.mean([asymmetry(models[n][1], data[k]) for k in small]))

    # ---- print ---------------------------------------------------------------------------------------------
    f = lambda t: f"{100 * t[0]:.2f}% [{100 * t[1]:.2f}, {100 * t[2]:.2f}]"
    print(f"\n{len(data)} test molecules ({atoms.min()}-{atoms.max()} atoms).  Median over molecules, 95% bootstrap interval.\n")
    for n in names:
        t = table[n]
        print(f"{t['label']}")
        print(f"   potential error, real charges    {f(t['potential_error_real_charges'])}   (worst decile {100 * t['potential_error_worst_decile']:.1f}%)")
        print(f"   potential error, random charges  {f(t['potential_error_random_charges'])}")
        print(f"   potential rmse                   {t['potential_rmse_kcal_per_mol_per_e']:.2f} kcal/mol per e")
        print(f"   solvation energy error           {t['energy_error_percent'][0]:.2f}% median,  MAE {t['energy_mae_kcal_per_mol']:.1f} kcal/mol")
        print(f"   energy differences between charge sets, rmse {t['energy_difference_rmse']:.1f} kcal/mol")
        if "asymmetry" in t:
            print(f"   asymmetry of R                   {t['asymmetry']:.1e}")
    print("\npaired difference of potential error, per molecule (positive = the other model is worse than the first):")
    for key, (m, lo, hi, worse) in paired.items():
        print(f"   {key}: median {100 * m:+.2f}% [{100 * lo:+.2f}, {100 * hi:+.2f}]   other model worse on {100 * worse:.0f}% of molecules")

    # ---- figures -------------------------------------------------------------------------------------------
    colour = lambda n: COLOURS["Generalized Born"] if n == "Generalized Born" else COLOURS[n.split()[0]]
    panel = lambda k: plt.subplots(1, k, figsize=(4.2 * k, 4.2), squeeze=False)

    fig, ax = panel(len(names))  # 1: potentials against Poisson-Boltzmann
    t = np.concatenate([x[0] for x in truth])
    for a, n in zip(ax[0], names):
        p = np.concatenate([x[0] for x in pred[n]])
        a.hexbin(t, p, gridsize=70, bins="log", cmap="Blues", mincnt=1)
        a.plot([t.min(), t.max()], [t.min(), t.max()], "k", lw=0.8)
        a.set_title(f"{table[n]['label']}\nrmse {table[n]['potential_rmse_kcal_per_mol_per_e']:.2f}")
        a.set_xlabel("Poisson-Boltzmann potential (kcal/mol per e)")
    ax[0][0].set_ylabel("predicted")
    fig.suptitle("Reaction potential at every atom, real charges, test molecules")
    fig.tight_layout(); fig.savefig(FIG / "1_potentials.png", dpi=160); plt.close(fig)

    fig, ax = panel(len(names))  # 2: solvation energies
    for a, n in zip(ax[0], names):
        a.scatter(table[n]["energy_pb"][:, 0], table[n]["energy"][:, 0], s=12, color=colour(n))
        lim = [table[n]["energy_pb"][:, 0].min(), table[n]["energy_pb"][:, 0].max()]
        a.plot(lim, lim, "k", lw=0.8)
        a.set_title(f"{table[n]['label']}\nmedian error {table[n]['energy_error_percent'][0]:.2f}%")
        a.set_xlabel("Poisson-Boltzmann energy (kcal/mol)")
    ax[0][0].set_ylabel("predicted")
    fig.suptitle("Solvation energy, real charges")
    fig.tight_layout(); fig.savefig(FIG / "2_energies.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))  # 3: does error grow with size?  (the question for the far field)
    for n in names:
        ax.scatter(atoms, 100 * table[n]["per_molecule_real"], s=8, alpha=0.3, color=colour(n))
        ax.plot(*running_median(atoms, 100 * table[n]["per_molecule_real"]), "-o", color=colour(n), label=table[n]["label"])
    ax.set_xlabel("atoms in molecule"); ax.set_ylabel("potential error (%)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "3_error_against_size.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))  # 4: where on the molecule is the error?  buried against exposed
    born = np.concatenate([m["born0"].numpy() for m in data])
    edges = np.quantile(born, np.linspace(0, 1, 7))
    middle = 0.5 * (edges[:-1] + edges[1:])
    for n in names:
        e = np.abs(np.concatenate([(p - t)[0] for p, t in zip(pred[n], truth)]))
        ax.plot(middle, [np.median(e[(born >= a) & (born <= b)]) for a, b in zip(edges[:-1], edges[1:])], "-o", color=colour(n), label=table[n]["label"])
    ax.set_xlabel("Born radius from GB (A): small = exposed, large = buried"); ax.set_ylabel("median |error| (kcal/mol per e)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "4_error_exposed_to_buried.png", dpi=160); plt.close(fig)

    fig, ax = panel(len(names))  # 5: energy differences, the quantity simulations actually use
    d_pb = (table[names[0]]["energy_pb"][:, 1:] - table[names[0]]["energy_pb"][:, :1]).ravel()
    for a, n in zip(ax[0], names):
        d = (table[n]["energy"][:, 1:] - table[n]["energy"][:, :1]).ravel()
        a.scatter(d_pb, d, s=4, alpha=0.4, color=colour(n))
        a.plot([d_pb.min(), d_pb.max()], [d_pb.min(), d_pb.max()], "k", lw=0.8)
        a.set_title(f"{table[n]['label']}\nrmse {table[n]['energy_difference_rmse']:.1f} kcal/mol")
        a.set_xlabel("Poisson-Boltzmann energy change (kcal/mol)")
    ax[0][0].set_ylabel("predicted")
    fig.suptitle("Energy change when the charges change (random set minus real set)")
    fig.tight_layout(); fig.savefig(FIG / "5_energy_differences.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.2))  # 6: training curves
    for spec in specs:
        kind, width = spec.split(":")
        log = json.loads((OUT / f"{kind}_w{width}_log.json").read_text())
        ax.plot([r["epoch"] for r in log], [100 * r["random"] for r in log], color=COLOURS[kind], label=f"{kind} (width {width})")
    ax.axhline(100 * np.median(table["Generalized Born"]["per_molecule_real"]), color=COLOURS["Generalized Born"], ls="--", label="Generalized Born")
    ax.set_xlabel("epoch"); ax.set_ylabel("validation potential error (%)"); ax.set_ylim(bottom=0); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "6_training.png", dpi=160); plt.close(fig)

    summary = {n: {k: v for k, v in t.items() if k not in ("per_molecule_real", "energy", "energy_pb")} for n, t in table.items()}
    (OUT / "test_metrics.json").write_text(json.dumps(dict(models=summary, paired=paired, molecules=len(data)), indent=1))
    print(f"\nfigures in {FIG}/, numbers in {OUT / 'test_metrics.json'}")


if __name__ == "__main__":
    main(sys.argv[1:])
