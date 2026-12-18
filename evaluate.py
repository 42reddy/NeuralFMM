"""Test-set evaluation: numbers and figures.

    python evaluate.py [width]

Uses every model with a checkpoint results/<kind>_w<width>.pt from train.py (local, local5, dressed, tree, fno,
fno_large, ...) and the test sets in data/.
The reference "uniform" is Coulomb / geometric mean of eps: Matheron's formula, what you would use with no learning.
Writes figures to results/figures/ and numbers to results/test_metrics.json.

The questions, in order:
  1. Does a far field help at all?                         tree against the local models and the FNOs, paired per medium
  2. Does the transfer need to see the medium?            tree against dressed; expected to matter more at large beta
  3. Does it carry over to larger systems?                 the same at 256 and 512, trained at 128 only
  4. Where is the error?                                   error against distance from a single charge
  5. Is it a proper Green's function?                      symmetry, linearity, uniform limit
  6. Is it cheaper than solving?                           time against conjugate gradients
"""
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import medium
import model
import train

OUT = train.OUT
FIG = OUT / "figures"
ORDER = ["local5", "local", "fno", "fno_large", "dressed", "tree"]  # the order in tables; others are appended
COLOURS = {"uniform": "#6b6b6b", "local5": "#8fb5d9", "local": "#2a6fb0", "fno": "#c9a0dc", "fno_large": "#7b3f9e",
           "dressed": "#5aa469", "tree": "#d9822b"}
TESTS = [("test128", "128 x 128 (as trained)"), ("test256", "256 x 256 (4x the sites)"), ("test512", "512 x 512 (16x the sites)")]
TESTS = [t for t in TESTS if (train.Path("data") / f"{t[0]}.npz").exists()]  # use whichever test sets were generated
SIZES = [int(t[0][4:]) for t in TESTS]
CHARGE_SETS = slice(0, 4)


def trained(width):
    found = [p.name[: -len(f"_w{width}.pt")] for p in OUT.glob(f"*_w{width}.pt")]
    return sorted(found, key=lambda n: ORDER.index(n) if n in ORDER else len(ORDER))


NAMES = ["uniform"] + trained(int(sys.argv[1]) if len(sys.argv) > 1 else 32)
PAIRS = [("tree", n) for n in NAMES[1:] if n != "tree"] + [("dressed", n) for n in ("local",) if "dressed" in NAMES and n in NAMES]


def models(width):
    nets = {}
    for name in NAMES:
        if name == "uniform":
            net = model.FMM("local", width=width, reach=1)
            torch.nn.init.zeros_(net.near[-1].weight)  # every correction zero: Coulomb / geometric mean
            torch.nn.init.zeros_(net.near[-1].bias)
        else:
            net = train.build(name, width)
            net.load_state_dict(torch.load(OUT / f"{name}_w{width}.pt", map_location=train.DEVICE))
        nets[name] = net.to(train.DEVICE).eval()
    return nets


def interval(values, rng, n=2000):
    """Median and its 95% bootstrap interval."""
    values = np.asarray(values)
    boot = np.median(values[rng.integers(0, len(values), (n, len(values)))], axis=1)
    return float(np.median(values)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def predict(net, data, k, sets):
    eps, rho = data["eps"][k:k + 1].to(train.DEVICE), data["rho"][k:k + 1, sets].to(train.DEVICE)
    with torch.no_grad():
        return net(eps, rho)[0].cpu()


def main(width=32):
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    nets = models(width)
    results, errors, data = {}, {}, {}
    for test, _ in TESTS:
        data[test] = train.load(test)
        batch = {"test128": 4, "test256": 2}.get(test, 1)
        for name, net in nets.items():
            errors[test, name] = train.evaluate(net, data[test], batch)  # (media, sets)
    settings = train.groups(data["test128"])
    sigmas = sorted({s for s, _ in settings})
    betas = sorted({b for _, b in settings})

    # ---- 1-3: errors and paired gains ------------------------------------------------------------------------------
    for test, label in TESTS:
        d = data[test]
        print(f"\n=== {label}: {len(d['eps'])} media x 4 charge sets.  Median relative error of phi [95% interval over media] ===")
        print("  sigma beta" + "".join(f"{n:>24s}" for n in NAMES) + "   " + "   ".join(f"{a} vs {b}" for a, b in PAIRS))
        for s, b in settings:
            pick = (d["sigma"] == s) & (d["beta"] == b)
            row, cells = {}, ""
            per_medium = {n: errors[test, n][pick][:, CHARGE_SETS].mean(axis=1) for n in NAMES}
            for n in NAMES:
                row[n] = interval(per_medium[n], rng)
                cells += f"{100 * row[n][0]:9.2f}% [{100 * row[n][1]:5.2f},{100 * row[n][2]:6.2f}]"
            gains = ""
            for a, c in PAIRS:
                gain = (per_medium[c] - per_medium[a]) / per_medium[c]  # fraction of c's error that a removes
                row[f"{a}_vs_{c}"] = interval(gain, rng) + (float((gain > 0).mean()),)
                gains += f"   {100 * row[f'{a}_vs_{c}'][0]:+6.1f}% (better on {100 * (gain > 0).mean():3.0f}%)"
            results[f"{test}_s{s:g}_b{b:g}"] = row
            print(f"  {s:5.1f} {b:4.1f}{cells}{gains}")

    # ---- 4: error against distance from one charge (Green's-function columns of test256) ----------------------------
    show = "test256" if "test256" in data else TESTS[-1][0]  # for the distance profile and the picture
    d = data[show]
    columns = list(range(4, 4 + d["columns"]))
    L = d["eps"].shape[-1]
    bins = np.unique(np.round(np.geomspace(1, L / 2, 16)).astype(int))
    profile = {}
    for s, b in settings:
        media = np.nonzero((d["sigma"] == s) & (d["beta"] == b))[0]
        for n in NAMES:
            sq = np.zeros(len(bins) - 1)
            for k in media:
                exact = d["phi"][k, columns]
                guess = predict(nets[n], d, k, columns)
                for c, col in enumerate(columns):
                    site = np.unravel_index(int(d["rho"][k, col].argmax()), (L, L))
                    r = medium.distance(L, site).cpu().numpy()
                    res = ((guess[c] - exact[c]) ** 2).numpy()
                    sq += [res[(r >= lo) & (r < hi)].sum() for lo, hi in zip(bins[:-1], bins[1:])]
            norm = sum(float((d["phi"][k, columns] ** 2).sum()) for k in media)
            profile[s, b, n] = sq / norm
    results["error_against_distance"] = {"bins": bins.tolist(), **{f"s{s:g}_b{b:g}_{n}": v.tolist() for (s, b, n), v in profile.items()}}

    # ---- 5: is it a proper Green's function? -----------------------------------------------------------------------
    print("\n=== properties of the learned Green's function (test128, first medium) ===")
    d = data["test128"]
    eps, rho = d["eps"][:1].to(train.DEVICE), d["rho"][:1, :2].to(train.DEVICE)
    flat = torch.full_like(eps, 2.5)
    for n in NAMES[1:]:
        with torch.no_grad():
            phi = nets[n](eps, rho)
            symmetry = float(((rho[0, 0] * phi[0, 1]).sum() - (rho[0, 1] * phi[0, 0]).sum()).abs() / (rho[0, 0] * phi[0, 1]).sum().abs())
            linearity = float((nets[n](eps, 2 * rho[:, :1] - 3 * rho[:, 1:]) - (2 * phi[:, :1] - 3 * phi[:, 1:])).abs().max() / phi.abs().max())
            exact = model.coulomb(rho) / 2.5
            uniform = float((nets[n](flat, rho) - exact).abs().max() / exact.abs().max())
        print(f"  {n:8s} asymmetry {symmetry:.1e}   nonlinearity {linearity:.1e}   uniform eps vs Coulomb/eps {uniform:.1e}   (float32)")
        results[f"{n}_checks"] = dict(asymmetry=symmetry, nonlinearity=linearity, uniform=uniform)

    # ---- 6: cost ---------------------------------------------------------------------------------------------------
    print("\n=== seconds for one medium and one charge set (this machine) ===")
    gen = torch.Generator().manual_seed(5)
    sync = lambda: torch.cuda.synchronize() if train.DEVICE.type == "cuda" else None
    for L in SIZES:
        e = medium.medium(L, 2.0, 2.0, gen)
        q = medium.charges(L, 1, gen)
        sync(); start = time.time()
        _, steps = medium.solve(e, q, tol=1e-4)  # the same accuracy as the models, roughly
        sync(); line = f"  L={L}:  conjugate gradients to 1e-4 {time.time() - start:.3f} ({steps} steps)"
        for n in NAMES[1:]:
            with torch.no_grad():
                ef, qf = e[None].float().to(train.DEVICE), q[None].float().to(train.DEVICE)
                nets[n](ef, qf); sync(); start = time.time()
                for _ in range(3):
                    nets[n](ef, qf)
                sync()
            line += f"   {n} {(time.time() - start) / 3:.3f}"
        print(line)

    # ---- figures ---------------------------------------------------------------------------------------------------
    fig, axes = plt.subplots(len(sigmas), 3, figsize=(13, 3.8 * len(sigmas)), sharey="row", squeeze=False)  # 1: error against beta
    for i, s in enumerate(sigmas):
        for ax, (test, label) in zip(axes[i], TESTS):
            for n in NAMES:
                ax.plot(betas, [100 * results[f"{test}_s{s:g}_b{b:g}"][n][0] for b in betas], "-o", color=COLOURS.get(n), label=n)
            ax.set_yscale("log"); ax.set_xlabel("beta (large = more structure at large scales)"); ax.set_title(f"{label}, sigma = {s:g}")
        axes[i, 0].set_ylabel("relative error of phi (%)")
    axes[0, 0].legend()
    fig.tight_layout(); fig.savefig(FIG / "1_error_against_beta.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, max(len(PAIRS), 1), figsize=(5 * max(len(PAIRS), 1), 4), sharey=True, squeeze=False)  # 2
    axes = axes[0]
    for ax, (a, c) in zip(axes, PAIRS):
        for (test, label), style in zip(TESTS, ["-o", "-s", "-^"]):
            for s, colour in zip(sigmas, ["#2a6fb0", "#d9822b"]):
                g = [results[f"{test}_s{s:g}_b{b:g}"][f"{a}_vs_{c}"] for b in betas]
                ax.errorbar(betas, [100 * x[0] for x in g], yerr=[[100 * (x[0] - x[1]) for x in g], [100 * (x[2] - x[0]) for x in g]],
                            fmt=style, color=colour, capsize=3, alpha=0.4 + 0.2 * TESTS.index((test, label)),
                            label=f"L={test[4:]}, sigma={s:g}")
        ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("beta"); ax.set_title(f"{a} vs {c}")
    axes[0].set_ylabel("error removed (% of the second model's error)"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "2_what_each_step_buys.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(len(sigmas), len(betas), figsize=(3.3 * len(betas), 3.2 * len(sigmas)), sharex=True, sharey="row", squeeze=False)  # 3
    centres = np.sqrt(bins[:-1] * bins[1:])
    for i, s in enumerate(sigmas):
        for ax, b in zip(axes[i], betas):
            for n in NAMES:
                ax.plot(centres, profile[s, b, n], "-o", ms=3, color=COLOURS.get(n), label=n)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"sigma = {s:g}, beta = {b:g}")
        axes[i, 0].set_ylabel("squared error in the ring / |phi|^2")
    for ax in axes[-1]:
        ax.set_xlabel("distance from the charge (sites)")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "3_error_against_distance.png", dpi=160); plt.close(fig)

    d = data[show]  # 4: one medium, largest beta and sigma
    k = int(np.nonzero((d["sigma"] == sigmas[-1]) & (d["beta"] == betas[-1]))[0][0])
    exact = d["phi"][k, 0]
    shown = [("medium: ln eps", d["eps"][k].log()), ("exact phi", exact)]
    for n in NAMES:
        shown.append((f"error, {n}", predict(nets[n], d, k, [0])[0] - exact))
    fig, axes = plt.subplots(1, len(shown), figsize=(3.4 * len(shown), 3.4))
    scale = float(exact.abs().max()) * 0.2
    for ax, (title, img) in zip(axes, shown):
        err = "error" in title
        im = ax.imshow(img, cmap="RdBu_r" if err else "viridis", vmin=-scale if err else None, vmax=scale if err else None)
        ax.set_title(title); ax.axis("off"); fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(FIG / "4_one_medium.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))  # 5: training curves
    for n in NAMES[1:]:
        log = json.loads((OUT / f"{n}_w{width}_log.json").read_text())
        ax.plot([r["epoch"] for r in log], [100 * r["mean"] for r in log], color=COLOURS.get(n), label=n)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation error (%), mean over settings"); ax.set_yscale("log"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "5_training.png", dpi=160); plt.close(fig)

    (OUT / "test_metrics.json").write_text(json.dumps(results, indent=1))
    print(f"\nfigures in {FIG}/, numbers in {OUT / 'test_metrics.json'}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
