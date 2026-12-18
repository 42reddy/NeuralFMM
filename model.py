"""Learned reaction field on an octree.

The potential at atom i from the other charges is   phi_i = sum_j R_ij q_j   (linear in q).

    R_ij = Generalized Born (Born radii from a small network)      every pair
         + learned correction c_ij                                  near pairs
    plus, for the tree model only,
         + learned far field from cells of the octree               far charges

near   = atoms whose smallest cells touch (3x3x3 block of 4 A cells)
far    = everything else, grouped into cells of 8, 16, 32 A as in the fast multipole method
"""
import numpy as np
import torch
from torch import nn

import gb

LEAF = 4.0  # Angstrom, smallest cell
LEVELS = 4  # cell sizes 4, 8, 16, 32
SPECIES = ["H", "C", "N", "O", "S"]
EPS_IN, EPS_OUT = 1.0, 80.0


def build_tree(x):
    """Cells, near pairs and far-field lists for one molecule (numpy, charge independent)."""
    n = len(x)
    lo = x.min(axis=0)
    cell_of, coords, centre, count, parent = [], [], [], [], []
    for level in range(LEVELS):
        index = np.floor((x - lo) / (LEAF * 2**level)).astype(int)
        c, inverse = np.unique(index, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        cell_of.append(inverse)
        coords.append(c)
        count.append(np.bincount(inverse))
        centre.append(np.stack([np.bincount(inverse, x[:, k]) for k in range(3)], axis=1) / count[-1][:, None])
    for level in range(LEVELS - 1):  # which cell one level up holds each cell
        up = np.zeros(len(coords[level]), dtype=int)
        up[cell_of[level]] = cell_of[level + 1]
        parent.append(up)

    # near: neighbouring smallest cells
    own = coords[0][cell_of[0]]
    near = np.abs(own[:, None] - own[None]).max(axis=2) <= 1
    covered = near.sum(axis=1)

    # far: cells whose parents touch my parent, but which do not touch me
    far = []
    for level in range(LEVELS):
        mine = coords[level][cell_of[level]]  # (n, 3) my cell
        touch = np.abs(mine[:, None] - coords[level][None]).max(axis=2) <= 1
        if level < LEVELS - 1:
            mine_up = coords[level + 1][cell_of[level + 1]]
            cells_up = coords[level + 1][parent[level]]
            parents_touch = np.abs(mine_up[:, None] - cells_up[None]).max(axis=2) <= 1
        else:
            parents_touch = np.ones_like(touch)
        atom, cell = np.nonzero(parents_touch & ~touch)
        covered = covered + np.bincount(atom, count[level][cell], minlength=n).astype(int)
        far.append((atom, cell))
    assert (covered == n).all(), "tree does not cover every pair"
    i, j = np.nonzero(near)
    return dict(cell_of=cell_of, centre=centre, count=count, parent=parent, far=far, near=(i, j))


def rbf(r, top, n=16):
    centres = torch.linspace(0, top, n, device=r.device)
    return torch.exp(-((r[..., None] - centres) ** 2) / (2 * (top / n) ** 2))


def mlp(n_in, width, n_out):
    return nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, n_out))


class ReactionField(nn.Module):
    def __init__(self, far=True, width=32):
        super().__init__()
        self.use_far, self.width = far, width
        self.atom_in = nn.Linear(len(SPECIES) + 3, width)
        self.message = nn.ModuleList([mlp(width + 16, width, width) for _ in range(2)])
        self.radius_head = nn.Linear(width, 1)
        self.near_head = mlp(2 * width + 16, width, 1)
        lasts = [self.radius_head, self.near_head[-1]]
        if far:
            self.summary = nn.ModuleList([mlp(width, width, width) for _ in range(LEVELS)])
            self.far_head = nn.ModuleList([mlp(2 * width + 17, width, 2) for _ in range(LEVELS)])
            lasts += [m[-1] for m in self.far_head]
        for last in lasts:
            nn.init.zeros_(last.weight)  # start exactly at plain Generalized Born
            nn.init.zeros_(last.bias)

    def forward(self, m, q):
        """m: one molecule (see data in train.py). q: (sets, atoms). Returns phi (sets, atoms)."""
        x, born0 = m["x"], m["born0"]
        n = len(x)
        # what each atom knows about its surroundings
        h = self.atom_in(torch.cat([m["species"], m["radius"][:, None], born0[:, None], 1 / born0[:, None]], dim=1))
        i, j = m["close"]
        r = (x[i] - x[j]).norm(dim=1)
        smooth = (0.5 * (1 + torch.cos(np.pi * r / 6.0)))[:, None]
        for message in self.message:
            incoming = message(torch.cat([h[j], rbf(r, 6.0)], dim=1)) * smooth
            h = h + torch.zeros_like(h).index_add(0, i, incoming)

        # Born radii, then the Generalized Born matrix for every pair
        born = born0 * torch.exp(self.radius_head(h)[:, 0])
        r2 = ((x[:, None] - x[None]) ** 2).sum(dim=2)
        bb = born[:, None] * born[None]
        R = -(1 / EPS_IN - 1 / EPS_OUT) / torch.sqrt(r2 + bb * torch.exp(-r2 / (4 * bb)))
        phi = q @ R.T

        # near correction, symmetric in i and j
        i, j = m["near"]
        r = (x[i] - x[j]).norm(dim=1)
        c = 0.05 * self.near_head(torch.cat([h[i] + h[j], h[i] * h[j], rbf(r, 14.0)], dim=1))[:, 0]
        phi = phi + torch.zeros_like(phi).index_add(1, i, c * q[:, j])

        if self.use_far:
            phi = phi + self.far_field(m, h, q)
        return phi

    def far_field(self, m, h, q):
        x = m["x"]
        out = torch.zeros_like(q)
        summary = None
        for level in range(LEVELS):
            cell_of, centre, count = m["cell_of"][level], m["centre"][level], m["count"][level]
            # upward pass: what the cell looks like (average of the atoms, or of the cells below)
            if level == 0:
                mean = h.new_zeros(len(count), self.width).index_add(0, cell_of, h) / count[:, None]
            else:
                below = m["parent"][level - 1]
                w = m["count"][level - 1][:, None]
                mean = h.new_zeros(len(count), self.width).index_add(0, below, summary * w) / count[:, None]
            summary = self.summary[level](mean)

            atom, cell = m["far"][level]
            if len(atom) == 0:
                continue
            # charge and dipole of every cell, for every charge set
            charge = q.new_zeros(len(q), len(count)).index_add(1, cell_of, q)
            dipole = q.new_zeros(len(q), len(count), 3).index_add(1, cell_of, q[:, :, None] * (x - centre[cell_of])[None])
            size = LEAF * 2**level
            d = x[atom] - centre[cell]
            dist = d.norm(dim=1)
            unit = d / dist[:, None]
            features = torch.cat([h[atom], summary[cell], rbf(dist / size, 8.0), (dist / size)[:, None]], dim=1)
            g = self.far_head[level](features)
            from_charge = g[:, 0] * charge[:, cell] / dist
            from_dipole = g[:, 1] * (dipole[:, cell] * unit[None]).sum(dim=2) / dist**2
            out = out.index_add(1, atom, 0.1 * (from_charge + from_dipole))
        return out


def prepare(x, radii, elements):
    """Everything about one molecule that does not depend on the charges, as tensors."""
    tree = build_tree(x)
    born0 = gb.obc_radii(x, radii, elements)
    r = np.linalg.norm(x[:, None] - x[None], axis=2)
    close = np.nonzero((r < 6.0) & (r > 0))
    t = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype)
    ints = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long)
    return dict(
        x=t(x), radius=t(radii), born0=t(born0),
        species=t(np.array([[e == s for s in SPECIES] for e in elements])),
        close=(ints(close[0]), ints(close[1])), near=(ints(tree["near"][0]), ints(tree["near"][1])),
        cell_of=[ints(a) for a in tree["cell_of"]], centre=[t(a) for a in tree["centre"]],
        count=[t(a) for a in tree["count"]], parent=[ints(a) for a in tree["parent"]],
        far=[(ints(a), ints(b)) for a, b in tree["far"]],
    )
