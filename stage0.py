"""Stage 0 of RESEARCH_PLAN.md, first part: is the solver right, and how fast?

    python stage0.py

Writes results/stage0/solver_checks.json.
"""
import json
import time
from pathlib import Path

import numpy as np

import poisson

OUT = Path("results/stage0")
SPACINGS = (1.0, 0.5, 0.25)


def born(radius, h, n_offsets=8, seed=0):
    """Relative energy error of one central charge, over random grid placements."""
    rng = np.random.default_rng(seed)
    exact = poisson.born_energy(1.0, radius)
    errors = []
    for _ in range(n_offsets):
        centre = rng.uniform(0, h, (1, 3))  # where the sphere sits relative to the grid
        q = np.ones(1)
        phi = poisson.reaction_potential(centre, np.array([radius]), centre, q, h=h, pad=max(8.0, 2 * radius))
        errors.append(poisson.solvation_energy(q, phi) / exact - 1)
    return {"radius": radius, "h": h, "mean_error": float(np.mean(errors)), "max_abs_error": float(np.max(np.abs(errors)))}


def kirkwood_charges():
    """Charges inside a 10 angstrom sphere at depths from the centre to 1.5 A below the surface."""
    rng = np.random.default_rng(1)
    r = np.array([0.0, 3.0, 5.0, 5.0, 7.0, 7.0, 8.0, 8.0, 8.5, 8.5])
    direction = rng.standard_normal((len(r), 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return r[:, None] * direction, rng.choice([-1.0, 1.0], len(r)) * 0.5


def kirkwood(h, pad=8.0, radius=10.0, shift=(0.0, 0.0, 0.0)):
    """One solve per charge, to get the whole matrix R and compare it entry by entry.

    `shift` moves sphere and charges together, relative to the grid.
    """
    x, q = kirkwood_charges()
    centre, radii = np.array([shift]), np.array([radius])
    exact = poisson.kirkwood_matrix(x, radius)
    R = np.zeros_like(exact)
    seconds = []
    for j in range(len(x)):
        unit = np.zeros(len(x))
        unit[j] = 1.0
        start = time.time()
        R[:, j], info = poisson.reaction_potential(centre, radii, x + centre, unit, h=h, pad=pad, return_info=True)
        seconds.append(time.time() - start)
    energy, energy_exact = poisson.solvation_energy(q, R @ q), poisson.solvation_energy(q, exact @ q)
    diagonal = np.eye(len(x), dtype=bool)

    def rel(mask):
        return float(np.linalg.norm((R - exact)[mask]) / np.linalg.norm(exact[mask]))

    return {"h": h, "pad": pad, "nodes": info["nodes"], "cg_steps": info["cg_steps"],
            "seconds_per_solve": float(np.median(seconds)),
            "energy_error": float(energy / energy_exact - 1),
            "self_terms_error": rel(diagonal), "pair_terms_error": rel(~diagonal),
            "asymmetry": float(np.linalg.norm(R - R.T) / np.linalg.norm(R))}


def kirkwood_placements(h, n_placements=4, seed=2, **kwargs):
    """Kirkwood errors over random placements: rms of the energy error, medians of the rest."""
    shifts = np.random.default_rng(seed).uniform(0, h, (n_placements, 3))
    rows = [kirkwood(h, shift=tuple(s), **kwargs) for s in shifts]
    out = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
    out["energy_error"] = float(np.sqrt(np.mean([r["energy_error"] ** 2 for r in rows])))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {"born": [], "kirkwood": [], "padding": []}

    print("Born ion: relative error in energy (mean, worst) over 8 grid placements")
    for radius in (1.5, 3.0, 10.0):
        for h in SPACINGS:
            if radius == 10.0 and h == 0.25:
                continue
            row = born(radius, h)
            results["born"].append(row)
            print(f"  a={radius:<4g} h={h:<5g} mean={row['mean_error']:+.4f}  worst={row['max_abs_error']:.4f}", flush=True)

    print("\nKirkwood sphere, radius 10, charges at depth")
    for h in SPACINGS:
        row = kirkwood_placements(h)
        results["kirkwood"].append(row)
        print(f"  h={h:<5g} nodes={row['nodes']:.0f}^3 cg={row['cg_steps']:<3.0f} t={row['seconds_per_solve']:6.2f}s  "
              f"energy={row['energy_error']:.4f} self={row['self_terms_error']:.4f} "
              f"pairs={row['pair_terms_error']:.4f} asym={row['asymmetry']:.1e}", flush=True)

    print("\nDistance from molecule to box wall (h = 0.5)")
    for pad in (4.0, 8.0, 16.0):
        row = kirkwood(0.5, pad=pad)  # one fixed placement, only the wall moves
        results["padding"].append(row)
        print(f"  pad={pad:<4g} energy={row['energy_error']:+.4f} self={row['self_terms_error']:.4f} "
              f"pairs={row['pair_terms_error']:.4f}", flush=True)

    (OUT / "solver_checks.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
