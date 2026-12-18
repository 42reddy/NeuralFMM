"""Stage 0 of RESEARCH_PLAN.md: how wrong is Generalized Born on real molecules?

    python compare.py matrix 1UAO [spacing]    PB reaction-field matrix, one solve per atom
    python compare.py report                   GB against PB for every finished matrix
    python compare.py energy 1ENH              total energy only: one PB solve
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import gb
import molecules
import poisson

OUT = Path("results/stage0")
_molecule = None


def _start(x, radii, h):
    global _molecule
    poisson.FFT_THREADS = 1
    _molecule = poisson.Molecule(x, radii, h=h)


def _column(j):
    q = np.zeros(len(_molecule.positions))
    q[j] = 1.0
    return j, _molecule.reaction_potential(q)


def matrix(name, h=0.5, processes=6):
    x, _, radii, _ = molecules.load(f"data/pqr/{name}.pqr")
    R = np.zeros((len(x), len(x)))
    start = time.time()
    with Pool(processes, initializer=_start, initargs=(x, radii, h)) as pool:
        for done, (j, column) in enumerate(pool.imap_unordered(_column, range(len(x))), 1):
            R[:, j] = column
            if done % 50 == 0 or done == len(x):
                print(f"{name} h={h:g}: {done}/{len(x)} solves, {(time.time() - start) / 60:.1f} min", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"R_{name}_h{h:g}.npz", R=R)


def errors(R, R_pb, q):
    """GB (R) against PB (R_pb), for the charges of the molecule."""
    energy, energy_pb = poisson.solvation_energy(q, R @ q), poisson.solvation_energy(q, R_pb @ q)
    pairs, pairs_pb = R * np.outer(q, q), R_pb * np.outer(q, q)
    off = ~np.eye(len(q), dtype=bool)
    rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
    return {"energy": float(energy), "energy_error": float(energy / energy_pb - 1),
            "atom_potential_error": rel(R @ q, R_pb @ q),
            "pair_error": rel(pairs[off], pairs_pb[off])}


def energy(name):
    x, q, radii, elements = molecules.load(f"data/pqr/{name}.pqr")
    pb = poisson.solvation_energy(q, poisson.Molecule(x, radii).reaction_potential(q))
    obc = poisson.solvation_energy(q, gb.matrix(x, gb.obc_radii(x, radii, elements)) @ q)
    row = {"molecule": name, "atoms": len(q), "pb_energy": float(pb), "standard_gb_energy_error": float(obc / pb - 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"energy_{name}.json").write_text(json.dumps(row, indent=2))
    print(f"{name}: N={len(q)} PB={pb:.1f} kcal/mol, standard GB {100 * (obc / pb - 1):+.2f}%", flush=True)


def report():
    rows = []
    for path in sorted(OUT.glob("R_*.npz")):
        _, name, spacing = path.stem.split("_")
        x, q, radii, elements = molecules.load(f"data/pqr/{name}.pqr")
        raw = np.load(path)["R"]
        R_pb = (raw + raw.T) / 2
        obc = gb.obc_radii(x, radii, elements)
        perfect = gb.perfect_radii(R_pb)
        row = {"molecule": name, "spacing": float(spacing[1:]), "atoms": len(q),
               "pb_energy": float(poisson.solvation_energy(q, R_pb @ q)),
               "asymmetry": float(np.linalg.norm(raw - raw.T) / np.linalg.norm(raw)),
               "radius_error": float(np.median(np.abs(obc / perfect - 1))),
               "standard_gb": errors(gb.matrix(x, obc), R_pb, q),
               "perfect_gb": errors(gb.matrix(x, perfect), R_pb, q)}
        rows.append(row)
        print(f"{name:5s} h={row['spacing']:<4g} N={row['atoms']:<5d} PB={row['pb_energy']:9.1f} kcal/mol  "
              f"OBC radii off by {100 * row['radius_error']:.0f}% (median)")
        for label in ("standard_gb", "perfect_gb"):
            e = row[label]
            print(f"      {label:12s} energy {100 * e['energy_error']:+6.2f}%   atom potential "
                  f"{100 * e['atom_potential_error']:6.2f}%   pair terms {100 * e['pair_error']:6.2f}%")
    (OUT / "gb_against_pb.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "matrix":
        matrix(sys.argv[2], *map(float, sys.argv[3:]))
    elif sys.argv[1] == "energy":
        energy(sys.argv[2])
    else:
        report()
