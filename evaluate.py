"""Test-set evaluation: numbers and figures.

    python evaluate.py [width]

Uses every model with a checkpoint results/<kind>_w<width>.pt from train.py (local, local5, dressed, tree, fno,
fno_large, ...) and the test sets in data/stokes/.
The reference "einstein" is the Oseen tensor / (1 + 2 phi): the particle-free fluid with Einstein's viscosity, what you
would use with no learning.
Writes figures to results/figures/ and numbers to results/test_metrics.json.

The questions, in order:
  1. Does a far field help at all?                         tree against the local models and the FNOs, paired per suspension
  2. Does the transfer need to see the suspension?        tree against dressed
  3. Does it carry over to larger systems?                 the same at 256 and 512 (trained at 128 and a little 256)
  4. Where is the error?                                   error against distance from a single point force
  5. Is it a proper Green's function?                      symmetry, linearity, particle-free limit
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
COLOURS = {"einstein": "#6b6b6b", "local5": "#8fb5d9", "local": "#2a6fb0", "fno": "#c9a0dc", "fno_large": "#7b3f9e",
           "dressed": "#5aa469", "tree": "#d9822b"}
TESTS = [("test128", "128 x 128"), ("test256", "256 x 256 (4x the sites)"), ("test512", "512 x 512 (16x the sites)")]
TESTS = [t for t in TESTS if (medium.DATA / f"{t[0]}.npz").exists()]  # use whichever test sets were generated
SIZES = [int(t[0][4:]) for t in TESTS]
FORCE_SETS = slice(0, 4)


def trained(width):
    found = [p.name[: -len(f"_w{width}.pt")] for p in OUT.glob(f"*_w{width}.pt")]
    return sorted(found, key=lambda n: ORDER.index(n) if n in ORDER else len(ORDER))


NAMES = ["einstein"] + trained(int(sys.argv[1]) if len(sys.argv) > 1 else 32)
PAIRS = [("tree", n) for n in NAMES[1:] if n != "tree"] + [("dressed", n) for n in ("local",) if "dressed" in NAMES and n in NAMES]


def models(width):
    nets = {}
    for name in NAMES:
        if name == "einstein":
            net = model.FMM("local", width=width, reach=1)
            torch.nn.init.zeros_(net.near[-1].weight)  # every correction zero: Oseen / (1 + 2 phi)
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
    mu, f = data["mu"][k:k + 1].to(train.DEVICE), data["force"][k:k + 1, sets].to(train.DEVICE)
    with torch.no_grad():
        return net(mu, f)[0].cpu()


def main(width=32):
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    nets = models(width)
    results, errors, data = {}, {}, {}
    for test, _ in TESTS:
        data[test] = train.load(test)
        batch = {"test128": 4, "test256": 2}.get(test, 1)
        for name, net in nets.items():
            errors[test, name] = train.evaluate(net, data[test], batch)  # (suspensions, sets)
    settings = train.groups(data["test128"])
    fractions = sorted({p for p, _ in settings})
    radii = sorted({r for _, r in settings})

    # ---- 1-3: errors and paired gains ------------------------------------------------------------------------------
    for test, label in TESTS:
        d = data[test]
        print(f"\n=== {label}: {len(d['mu'])} suspensions x 4 force sets.  Median relative error of u [95% interval over suspensions] ===")
        print("   phi    R" + "".join(f"{n:>24s}" for n in NAMES) + "   " + "   ".join(f"{a} vs {b}" for a, b in PAIRS))
        for p, r in settings:
            pick = (d["fraction"] == p) & (d["radius"] == r)
            row, cells = {}, ""
            per = {n: errors[test, n][pick][:, FORCE_SETS].mean(axis=1) for n in NAMES}
            for n in NAMES:
                row[n] = interval(per[n], rng)
                cells += f"{100 * row[n][0]:9.2f}% [{100 * row[n][1]:5.2f},{100 * row[n][2]:6.2f}]"
            gains = ""
            for a, c in PAIRS:
                gain = (per[c] - per[a]) / per[c]  # fraction of c's error that a removes
                row[f"{a}_vs_{c}"] = interval(gain, rng) + (float((gain > 0).mean()),)
                gains += f"   {100 * row[f'{a}_vs_{c}'][0]:+6.1f}% (better on {100 * (gain > 0).mean():3.0f}%)"
            results[f"{test}_{train.key(p, r)}"] = row
            print(f"  {p:4.2f} {r:4g}{cells}{gains}")

    # ---- 4: error against distance from one point force (Green's-function columns of test256) -----------------------
    show = "test256" if "test256" in data else TESTS[-1][0]
    d = data[show]
    columns = list(range(4, 4 + d["columns"]))
    L = d["mu"].shape[-1]
    bins = np.unique(np.round(np.geomspace(1, L / 2, 16)).astype(int))
    profile = {}
    for p, r in settings:
        picked = np.nonzero((d["fraction"] == p) & (d["radius"] == r))[0]
        for n in NAMES:
            sq = np.zeros(len(bins) - 1)
            for k in picked:
                exact = d["velocity"][k, columns]
                guess = predict(nets[n], d, k, columns)
                for c, col in enumerate(columns):
                    site = np.unravel_index(int(d["force"][k, col].abs().sum(0).argmax()), (L, L))
                    dist = medium.distance(L, site).cpu().numpy()
                    res = ((guess[c] - exact[c]) ** 2).sum(0).numpy()
                    sq += [res[(dist >= lo) & (dist < hi)].sum() for lo, hi in zip(bins[:-1], bins[1:])]
            norm = sum(float((d["velocity"][k, columns] ** 2).sum()) for k in picked)
            profile[p, r, n] = sq / norm
    results["error_against_distance"] = {"bins": bins.tolist(), **{f"{train.key(p, r)}_{n}": v.tolist() for (p, r, n), v in profile.items()}}

    # ---- 5: is it a proper Green's function? -----------------------------------------------------------------------
    print("\n=== properties of the learned Green's function (test128, first suspension) ===")
    d = data["test128"]
    mu, f = d["mu"][:1].to(train.DEVICE), d["force"][:1, :2].to(train.DEVICE)
    flat = torch.full_like(mu, 2.5)
    for n in NAMES[1:]:
        with torch.no_grad():
            u = nets[n](mu, f)
            symmetry = float(((f[0, 0] * u[0, 1]).sum() - (f[0, 1] * u[0, 0]).sum()).abs() / (f[0, 0] * u[0, 1]).sum().abs())
            linearity = float((nets[n](mu, 2 * f[:, :1] - 3 * f[:, 1:]) - (2 * u[:, :1] - 3 * u[:, 1:])).abs().max() / u.abs().max())
            exact = model.oseen(f - f.mean(dim=(-2, -1), keepdim=True)) / 2.5
            fluid = float((nets[n](flat, f) - exact).abs().max() / exact.abs().max())
        print(f"  {n:9s} asymmetry {symmetry:.1e}   nonlinearity {linearity:.1e}   uniform mu vs Oseen/mu {fluid:.1e}   (float32)")
        results[f"{n}_checks"] = dict(asymmetry=symmetry, nonlinearity=linearity, uniform=fluid)

    # ---- 6: cost ---------------------------------------------------------------------------------------------------
    print("\n=== seconds for one suspension and one force set (this machine) ===")
    gen = torch.Generator().manual_seed(5)
    sync = lambda: torch.cuda.synchronize() if train.DEVICE.type == "cuda" else None
    for L in SIZES:
        m = medium.particles(L, 5, 0.25, gen)
        q = medium.forces(L, 1, gen)
        sync(); start = time.time()
        _, steps = medium.solve(m, q, tol=1e-4)  # the same accuracy as the models, roughly
        sync(); line = f"  L={L}:  conjugate gradients to 1e-4 {time.time() - start:.3f} ({steps} steps)"
        for n in NAMES[1:]:
            with torch.no_grad():
                mf, qf = m[None].float().to(train.DEVICE), q[None].float().to(train.DEVICE)
                nets[n](mf, qf); sync(); start = time.time()
                for _ in range(3):
                    nets[n](mf, qf)
                sync()
            line += f"   {n} {(time.time() - start) / 3:.3f}"
        print(line)

    # ---- figures ---------------------------------------------------------------------------------------------------
    fig, axes = plt.subplots(len(fractions), len(TESTS), figsize=(4.4 * len(TESTS), 3.8 * len(fractions)), sharey="row", squeeze=False)  # 1
    for i, p in enumerate(fractions):
        for ax, (test, label) in zip(axes[i], TESTS):
            for n in NAMES:
                ax.plot(radii, [100 * results[f"{test}_{train.key(p, r)}"][n][0] for r in radii], "-o", color=COLOURS.get(n), label=n)
            ax.set_yscale("log"); ax.set_xlabel("particle radius R (sites)"); ax.set_title(f"{label}, phi = {p:g}")
        axes[i, 0].set_ylabel("relative error of u (%)")
    axes[0, 0].legend()
    fig.tight_layout(); fig.savefig(FIG / "1_error_against_radius.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, max(len(PAIRS), 1), figsize=(5 * max(len(PAIRS), 1), 4), sharey=True, squeeze=False)  # 2
    axes = axes[0]
    for ax, (a, c) in zip(axes, PAIRS):
        for (test, label), style in zip(TESTS, ["-o", "-s", "-^"]):
            for p, colour in zip(fractions, ["#2a6fb0", "#d9822b"]):
                g = [results[f"{test}_{train.key(p, r)}"][f"{a}_vs_{c}"] for r in radii]
                ax.errorbar(radii, [100 * x[0] for x in g], yerr=[[100 * (x[0] - x[1]) for x in g], [100 * (x[2] - x[0]) for x in g]],
                            fmt=style, color=colour, capsize=3, alpha=0.4 + 0.2 * TESTS.index((test, label)),
                            label=f"L={test[4:]}, phi={p:g}")
        ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("particle radius R"); ax.set_title(f"{a} vs {c}")
    axes[0].set_ylabel("error removed (% of the second model's error)"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "2_what_each_step_buys.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(len(fractions), len(radii), figsize=(3.3 * len(radii), 3.2 * len(fractions)), sharex=True, sharey="row", squeeze=False)  # 3
    centres = np.sqrt(bins[:-1] * bins[1:])
    for i, p in enumerate(fractions):
        for ax, r in zip(axes[i], radii):
            for n in NAMES:
                ax.plot(centres, profile[p, r, n], "-o", ms=3, color=COLOURS.get(n), label=n)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"phi = {p:g}, R = {r:g}")
        axes[i, 0].set_ylabel("squared error in the ring / |u|^2")
    for ax in axes[-1]:
        ax.set_xlabel("distance from the force (sites)")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "3_error_against_distance.png", dpi=160); plt.close(fig)

    d = data[show]  # 4: one suspension, largest particles, most crowded; the x component of the flow
    k = int(np.nonzero((d["fraction"] == fractions[-1]) & (d["radius"] == radii[-1]))[0][0])
    exact = d["velocity"][k, 0, 0]
    shown = [("suspension", (d["mu"][k] > 1).float()), ("exact u_x", exact)]
    for n in NAMES:
        shown.append((f"error, {n}", predict(nets[n], d, k, [0])[0, 0] - exact))
    fig, axes = plt.subplots(1, len(shown), figsize=(3.4 * len(shown), 3.4))
    scale = float(exact.abs().max()) * 0.2
    for ax, (title, img) in zip(axes, shown):
        err = "error" in title
        im = ax.imshow(img, cmap="RdBu_r" if err else "viridis", vmin=-scale if err else None, vmax=scale if err else None)
        ax.set_title(title); ax.axis("off"); fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(FIG / "4_one_suspension.png", dpi=160); plt.close(fig)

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
