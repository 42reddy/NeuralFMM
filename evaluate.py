"""Test-set evaluation: numbers and figures.

    python evaluate.py [width]

Needs results/local_w<width>.pt and results/tree_w<width>.pt from train.py, and the test sets in data/.
The reference is the best uniform medium (what the models start from, before any learning).
Writes figures to results/figures/ and numbers to results/test_metrics.json.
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
import train

OUT = train.OUT
FIG = OUT / "figures"
NAMES = ["uniform medium", "local", "tree"]
COLOURS = {"uniform medium": "#6b6b6b", "local": "#2a6fb0", "tree": "#d9822b"}
TESTS = [("test128", "128 x 128 (as trained)"), ("test256", "256 x 256 (4x the sites)"), ("test512", "512 x 512 (16x the sites)")]
SOURCES = {"white noise": [0, 1, 2, 3], "smooth": [4], "point": [5]}


def models(width):
    nets = {}
    for name in NAMES:
        net = train.build("tree" if name == "tree" else "local", width).to(train.DEVICE)
        net.shift.data.fill_(0.6)
        if name != "uniform medium":
            kind = name
            net.load_state_dict(torch.load(OUT / f"{kind}_w{width}.pt", map_location=train.DEVICE))
        else:
            for p in net.parameters():
                p.requires_grad_(False)  # untouched: zero corrections, the uniform-medium propagator only
        nets[name] = net.eval()
    return nets


def interval(values, rng, n=2000):
    values = np.asarray(values)
    boot = np.median(values[rng.integers(0, len(values), (n, len(values)))], axis=1)
    return float(np.median(values)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main(width=32):
    FIG.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    nets = models(width)
    results, errors, data = {}, {}, {}
    for test, _ in TESTS:
        data[test] = train.load(test)
        batch = 4 if test == "test128" else 1
        for name, net in nets.items():
            errors[test, name] = train.evaluate(net, data[test], batch)  # (fields, sources)
    xis = sorted(set(data["test128"]["xi"]))

    # ---- numbers -------------------------------------------------------------------------------------------
    for test, label in TESTS:
        xi = data[test]["xi"]
        print(f"\n=== {label}: {len(xi)} fields, white-noise sources.  Median relative error [95% interval over fields] ===")
        print("   xi  " + "".join(f"{n:>26s}" for n in NAMES) + "      tree better than local (paired)")
        for x in xis:
            row, cells = {}, ""
            for name in NAMES:
                per_field = errors[test, name][xi == x][:, SOURCES["white noise"]].mean(axis=1)
                row[name] = interval(per_field, rng)
                cells += f"{100 * row[name][0]:10.2f}% [{100 * row[name][1]:5.2f}, {100 * row[name][2]:5.2f}]"
            gain = (errors[test, "local"][xi == x][:, :4].mean(axis=1) - errors[test, "tree"][xi == x][:, :4].mean(axis=1))
            paired = interval(gain, rng)
            row["tree_gain"] = paired + (float((gain > 0).mean()),)
            results[f"{test}_xi{x}"] = row
            print(f"  {x:3d} {cells}      {100 * paired[0]:+.2f}% [{100 * paired[1]:+.2f}, {100 * paired[2]:+.2f}]  better on {100 * (gain > 0).mean():.0f}%")

    print("\n=== other sources, same medium (the model is an operator: does it work for f it was not trained on?), 128 x 128 ===")
    xi = data["test128"]["xi"]
    for kind, columns in list(SOURCES.items())[1:]:
        print(f"{kind}:  " + "   ".join(f"xi={x}: " + "/".join(f"{100 * np.median(errors['test128', n][xi == x][:, columns]):.1f}" for n in NAMES) for x in xis) + "   (uniform/local/tree, %)")

    # ---- is the learned propagator a proper one? ---------------------------------------------------------------
    d = data["test128"]
    V, f = d["V"][:1].to(train.DEVICE), d["f"][:1, :2].to(train.DEVICE)
    for name in NAMES[1:]:
        with torch.no_grad():
            a, b = f[:, :1], f[:, 1:]
            Ga, Gb = nets[name](V, a), nets[name](V, b)
            combo = nets[name](V, 2 * a + 3 * b)
            symmetry = float(((a * Gb).sum() - (b * Ga).sum()).abs() / (a * Gb).sum().abs())
            linearity = float((combo - 2 * Ga - 3 * Gb).abs().max() / combo.abs().max())
        print(f"{name}: asymmetry <a,Gb> - <b,Ga> = {symmetry:.1e}, nonlinearity in f = {linearity:.1e}")
        results[f"{name}_checks"] = dict(asymmetry=symmetry, nonlinearity=linearity)

    # ---- cost -----------------------------------------------------------------------------------------------
    print("\nseconds for one field, one source (this machine):")
    for L in (128, 256, 512):
        row = ""
        for name in NAMES[1:]:
            v = torch.rand(1, L, L, device=train.DEVICE) + 0.01
            s = torch.randn(1, 1, L, L, device=train.DEVICE)
            with torch.no_grad():
                nets[name](v, s)
                if train.DEVICE.type == "cuda":
                    torch.cuda.synchronize()
                start = time.time()
                for _ in range(3):
                    nets[name](v, s)
                if train.DEVICE.type == "cuda":
                    torch.cuda.synchronize()
            row += f"  {name} {(time.time() - start) / 3:.3f}"
        print(f"  L={L}:{row}")

    # ---- figures ------------------------------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)  # 1: error against screening length, three system sizes
    for ax, (test, label) in zip(axes, TESTS):
        xi = data[test]["xi"]
        for name in NAMES:
            m = [np.median(errors[test, name][xi == x][:, :4].mean(axis=1)) for x in xis]
            ax.plot(xis, 100 * np.array(m), "-o", color=COLOURS[name], label=name)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("screening length xi (sites)"); ax.set_title(label)
    axes[0].set_ylabel("relative error of u (%)"); axes[0].legend()
    fig.tight_layout(); fig.savefig(FIG / "1_error_against_screening_length.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))  # 2: the hypothesis: does the tree help more when xi is large?
    for (test, label), style in zip(TESTS, ["-o", "-s", "-^"]):
        xi = data[test]["xi"]
        gains = [results[f"{test}_xi{x}"]["tree_gain"] for x in xis]
        base = [np.median(errors[test, "local"][xi == x][:, :4].mean(axis=1)) for x in xis]
        ax.errorbar(xis, [100 * g[0] / b for g, b in zip(gains, base)], yerr=[[100 * (g[0] - g[1]) / b for g, b in zip(gains, base)], [100 * (g[2] - g[0]) / b for g, b in zip(gains, base)]],
                    fmt=style + "", capsize=3, label=label)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log", base=2); ax.set_xlabel("screening length xi (sites)"); ax.set_ylabel("error removed by the far field (% of local error)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "2_what_the_far_field_buys.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, len(xis), figsize=(3 * len(xis), 3.4), sharey=True)  # 3: the propagator itself, from a point source
    d = data["test256"]
    for ax, x in zip(axes, xis):
        k = int(np.nonzero(d["xi"] == x)[0][0])
        V, f, u = (d[key][k:k + 1].to(train.DEVICE) for key in ("V", "f", "u"))
        centre = (128, 128)
        bins = np.unique(np.round(np.geomspace(1, 100, 14)).astype(int))
        ax.plot(bins[:-1], medium.annular_average(u[0, 5].cpu().numpy(), centre, bins), "k", lw=2, label="exact")
        for name in NAMES:
            with torch.no_grad():
                g = nets[name](V, f[:, 5:6])[0, 0].cpu().numpy()
            ax.plot(bins[:-1], medium.annular_average(g, centre, bins), "--", color=COLOURS[name], label=name)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"xi = {x}"); ax.set_xlabel("distance from source (sites)")
    axes[0].set_ylabel("propagator, angular average"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "3_propagator_from_a_point.png", dpi=160); plt.close(fig)

    xi_show = 32  # 4: one field, 256 x 256
    k = int(np.nonzero(d["xi"] == xi_show)[0][0])
    V, f, u = (d[key][k:k + 1].to(train.DEVICE) for key in ("V", "f", "u"))
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6))
    shown = [("medium: log V", V[0].log().cpu()), ("exact u", u[0, 0].cpu())]
    for name in NAMES:
        with torch.no_grad():
            shown.append((f"error, {name}", (nets[name](V, f)[0, 0] - u[0, 0]).cpu()))
    for ax, (title, img) in zip(axes, shown):
        scale = float(u[0, 0].abs().max()) * 0.2 if "error" in title else None
        im = ax.imshow(img, cmap="RdBu_r" if "error" in title else "viridis", vmin=-scale if scale else None, vmax=scale)
        ax.set_title(title); ax.axis("off"); fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(FIG / "4_one_field.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))  # 5: training curves
    for name in NAMES[1:]:
        log = json.loads((OUT / f"{name}_w{width}_log.json").read_text())
        ax.plot([r["epoch"] for r in log], [100 * r["mean"] for r in log], color=COLOURS[name], label=name)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation error (%), mean over screening lengths"); ax.set_yscale("log"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "5_training.png", dpi=160); plt.close(fig)

    (OUT / "test_metrics.json").write_text(json.dumps(results, indent=1))
    print(f"\nfigures in {FIG}/, numbers in {OUT / 'test_metrics.json'}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
