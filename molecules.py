"""Atoms, charges and radii from the .pqr files written by pdb2pqr.

Charges are AMBER's. Radii are the mbondi2 set, the one the OBC Born radii were
fitted with, and are used for both the PB surface and GB.
"""
import numpy as np

RADII = {"H": 1.2, "C": 1.7, "N": 1.55, "O": 1.5, "S": 1.8}
RADIUS_H_ON_N = 1.3


def load(path):
    """Returns positions (N, 3), charges, radii, elements."""
    x, q, names = [], [], []
    for line in open(path):
        if line.startswith(("ATOM", "HETATM")):
            fields = line.split()
            names.append(fields[2])
            x.append([float(v) for v in fields[-5:-2]])
            q.append(float(fields[-2]))
    x, q = np.array(x), np.array(q)
    elements = np.array([name.lstrip("0123456789")[0] for name in names])
    radii = np.array([RADII[e] for e in elements])
    heavy = np.nonzero(elements != "H")[0]
    for i in np.nonzero(elements == "H")[0]:
        partner = heavy[np.argmin(((x[heavy] - x[i]) ** 2).sum(axis=1))]
        if elements[partner] == "N":
            radii[i] = RADIUS_H_ON_N
    return x, q, radii, elements
