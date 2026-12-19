"""A fast multipole method for learned radial kernels in molecules.

Every atom i carries, in each of C channels, a charge q_ic and (optionally) a dipole mu_ic.  Channel c has its own
radial kernel phi_c(r).  The block returns, at every atom, the potential and the field of all the other atoms,

    V_ic = sum_{j != i} [ q_jc phi_c(r_ij) - mu_jc . grad phi_c(r_ij) ],        E_ic = - grad_i V_ic,

where the sum runs over the atoms of the same molecule.  The direct sum costs N^2; the multipole method costs N:

    octree       cells of width w, 2w, 4w, ...; the top level is reached when every molecule fits in (top + 1)^3 cells
    near field   atoms in neighbouring finest cells (at most `near` cells apart) interact directly           (P2P)
    far field    each cell summarises its atoms by Cartesian moments  M_b = sum_j q_j x_j^b  up to degree p   (P2M)
                 moments are shifted to the parent cell, exactly                                              (M2M)
                 a cell turns the moments of every well-separated cell into a Taylor expansion of the
                 potential around its own centre, using derivatives of the kernel                             (M2L)
                 expansions are shifted down to the children, exactly                                         (L2L)
                 each atom evaluates the expansion of its finest cell, and its gradient for the field         (L2P)

The only approximation is the truncation of the Taylor series at degree p in M2L.  It is exact for any kernel that
is a polynomial in r^2 of low enough order, which the self-test uses to check every step separately.

Kernels are radial, so their derivative tensors follow from the derivatives g_k = (d/ds)^k phi with s = r^2 / 2:

    d^n phi / dx_i1 ... dx_in = sum over ways of pairing some of the indices
                                (product of delta for each pair) (product of x for each unpaired index) g_(n - pairs)

This makes the M2L transfer exactly equivariant under rotations, and T(-d) = T(d)^T makes the whole operator
symmetric: sum_i q'_i V_i(q) = sum_i q_i V_i(q').

Run `python fmm.py` for the self-test.
"""

import math
import time
from functools import lru_cache

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


# -- multi-indices ---------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def powers(p):
    """All (a, b, c) with a + b + c <= p, ordered by degree: the monomials x^a y^b z^c."""
    return tuple((a, b, n - a - b) for n in range(p + 1) for a in range(n, -1, -1) for b in range(n - a, -1, -1))


def _factorial(index):
    return math.prod(math.factorial(k) for k in index)


def monomials(x, p):
    """(..., 3) -> (..., M) all monomials up to degree p."""
    each = [torch.stack([x[..., a] ** k for k in range(p + 1)], -1) for a in range(3)]  # (..., p + 1) per axis
    P = torch.tensor(powers(p), device=x.device)
    return each[0][..., P[:, 0]] * each[1][..., P[:, 1]] * each[2][..., P[:, 2]]


@lru_cache(maxsize=None)
def _gradient_table(p):
    """d/dx_a of monomial m is coefficient[m, a] * monomial index[m, a] (coefficient 0 when the power is 0)."""
    P = powers(p)
    where = {m: k for k, m in enumerate(P)}
    index, coefficient = torch.zeros(len(P), 3, dtype=torch.long), torch.zeros(len(P), 3)
    for k, m in enumerate(P):
        for a in range(3):
            if m[a] > 0:
                lower = list(m)
                lower[a] -= 1
                index[k, a], coefficient[k, a] = where[tuple(lower)], m[a]
    return index, coefficient


def monomial_gradients(x, p):
    """(..., 3) -> (..., M, 3) gradients of all monomials up to degree p."""
    index, coefficient = _gradient_table(p)
    return monomials(x, p)[..., index.to(x.device)] * coefficient.to(x)


@lru_cache(maxsize=None)
def _shift_table(p):
    """(x + t)^b = sum_{b' <= b} binom(b, b') t^(b - b') x^b'.  Table of the monomial of t and the coefficient."""
    P = powers(p)
    where = {m: k for k, m in enumerate(P)}
    index, coefficient = torch.zeros(len(P), len(P), dtype=torch.long), torch.zeros(len(P), len(P))
    for i, b in enumerate(P):
        for j, c in enumerate(P):
            if all(c[a] <= b[a] for a in range(3)):
                index[i, j] = where[tuple(b[a] - c[a] for a in range(3))]
                coefficient[i, j] = math.prod(math.comb(b[a], c[a]) for a in range(3))
    return index, coefficient


def shift(t, p):
    """(n, 3) -> (n, M, M) matrix S(t), with t = child centre - parent centre.
    Moments go up, M_parent = S M_child; Taylor expansions go down, L_child = S^T L_parent.  Both are exact."""
    index, coefficient = _shift_table(p)
    return monomials(t, p)[:, index.to(t.device)] * coefficient.to(t)


@lru_cache(maxsize=None)
def _derivative_table(order):
    """W[g, e, k]: d^g phi = sum_{e, k} W[g, e, k] x^e g_k for every multi-index g of degree <= order."""
    P = powers(order)
    where = {m: k for k, m in enumerate(P)}
    W = torch.zeros(len(P), len(P), order + 1, dtype=torch.float64)
    for gi, g in enumerate(P):
        for m in [(i, j, k) for i in range(g[0] // 2 + 1) for j in range(g[1] // 2 + 1) for k in range(g[2] // 2 + 1)]:
            ways = math.prod(math.factorial(g[a]) / (math.factorial(m[a]) * 2 ** m[a] * math.factorial(g[a] - 2 * m[a]))
                             for a in range(3))
            W[gi, where[tuple(g[a] - 2 * m[a] for a in range(3))], sum(g) - sum(m)] += ways
    return W


@lru_cache(maxsize=None)
def _transfer_table(p):
    """T[a, b] = (-1)^|b| d^(a + b) phi / (a! b!): the index of a + b among the degree-2p multi-indices and the factor."""
    P, Q = powers(p), powers(2 * p)
    where = {m: k for k, m in enumerate(Q)}
    index, factor = torch.zeros(len(P), len(P), dtype=torch.long), torch.zeros(len(P), len(P), dtype=torch.float64)
    for i, a in enumerate(P):
        for j, b in enumerate(P):
            index[i, j] = where[tuple(a[k] + b[k] for k in range(3))]
            factor[i, j] = (-1) ** sum(b) / (_factorial(a) * _factorial(b))
    return index, factor


def kernel_derivatives(kernel, d, order):
    """(n, 3) -> (n, C, G) all Cartesian derivatives of phi_c at d up to the given order."""
    G = kernel.radial((d * d).sum(-1) / 2, order)  # (n, C, order + 1)
    W = _derivative_table(order).to(d)
    return torch.einsum("ne,nck,gek->ncg", monomials(d, order), G, W)


def transfer(kernel, d, p):
    """(n, 3) centre of the target cell minus centre of the source cell -> (n, C, M, M) M2L matrices.

    phi(d + a - b) = sum_{alpha, beta} d^(alpha + beta) phi(d) a^alpha (-b)^beta / (alpha! beta!), with a and b the
    positions of target and source relative to their cell centres."""
    index, factor = _transfer_table(p)
    return kernel_derivatives(kernel, d, 2 * p)[..., index.to(d.device)] * factor.to(d)


# -- kernels ---------------------------------------------------------------------------------------------------------
class RadialKernel(nn.Module):
    """phi_c(r) = sum_k coefficient[c, k] f_k(r), with smooth basis functions written in s = r^2 / 2:

        softened powers  f = (r^2 + a^2)^(-n/2)   n = 1 electrostatics, n = 6 dispersion, ...
        Gaussians        f = exp(-r^2 / (2 w^2))

    Each basis function is scaled to 1 at r = reference, so the coefficients are of order one.

    With `on` set, phi is multiplied by a smooth switch that rises from 0 at r = 0 to exactly 1 at r = on: bonded
    neighbours are left to the local network.  The multipole method stays valid as long as atoms in well-separated
    cells are further apart than `on`, that is near * width >= on."""

    POWERS = ((1, 1.0), (1, 4.0), (3, 2.0), (6, 2.0), (6, 4.0))  # (n, a) in Angstrom
    GAUSSIANS = (2.0, 4.0, 8.0)  # widths in Angstrom

    def __init__(self, channels, powers=POWERS, gaussians=GAUSSIANS, reference=5.0, scale=0.1, on=None):
        super().__init__()
        self.channels, self.on = channels, on
        n = torch.tensor([float(k) for k, _ in powers], dtype=torch.float64)
        a = torch.tensor([a for _, a in powers], dtype=torch.float64)
        w = torch.tensor(gaussians, dtype=torch.float64)
        self.register_buffer("n", n)
        self.register_buffer("a2", a ** 2)
        self.register_buffer("w2", w ** 2)
        norm = torch.cat([(reference ** 2 + a ** 2) ** (n / 2), torch.exp(reference ** 2 / (2 * w ** 2))])
        self.register_buffer("norm", norm)
        self.coefficient = nn.Parameter(scale * torch.randn(channels, len(powers) + len(gaussians)))

    def basis(self, s, order):
        """(...) -> (..., K, order + 1): g_k = (d/ds)^k f for every basis function."""
        u = 2 * s[..., None].to(self.n) + self.a2  # (..., Kp)
        nu = -self.n / 2
        out, falling = [], torch.ones_like(nu)
        for k in range(order + 1):
            out.append(2 ** k * falling * u ** (nu - k))
            falling = falling * (nu - k)
        power = torch.stack(out, -1)
        gauss = torch.exp(-s[..., None].to(self.n) / self.w2)
        gauss = torch.stack([(-1 / self.w2) ** k * gauss for k in range(order + 1)], -1)
        return torch.cat([power, gauss], -2) * self.norm[:, None]

    def radial(self, s, order):
        """(...) -> (..., C, order + 1): g_k = (d/ds)^k phi_c."""
        g = torch.einsum("...kd,ck->...cd", self.basis(s, order).to(s.dtype), self.coefficient.to(s.dtype))
        if self.on is None:
            return g
        w = self.switch(s, order)  # (w phi)^(k) = sum_j binom(k, j) w^(j) phi^(k - j)
        return torch.stack([sum(math.comb(k, j) * w[j][..., None] * g[..., k - j] for j in range(k + 1))
                            for k in range(order + 1)], -1)

    def switch(self, s, order):
        """w = 10 t^3 - 15 t^4 + 6 t^5 with t = (r / on)^2, and 1 beyond r = on; with its derivatives in s."""
        top = self.on ** 2 / 2
        t = s / top
        out = []
        for k in range(order + 1):
            inside = sum(c * math.perm(n, k) / top ** k * t ** (n - k) for n, c in ((3, 10), (4, -15), (5, 6)) if n >= k)
            out.append(torch.where(t < 1, inside, torch.full_like(t, 1.0 if k == 0 else 0.0)))
        return out

    def forward(self, r):
        """phi_c(r) for plotting: (...) -> (..., C)."""
        return self.radial(r * r / 2, 0)[..., 0]


class PolynomialKernel(nn.Module):
    """phi_c = sum_k coefficient[c, k] s^k with s = r^2 / 2.  Its Taylor series ends, so degree >= degree of phi in r
    makes the multipole method exact: the self-test of every step."""

    def __init__(self, coefficient):
        super().__init__()
        self.register_buffer("coefficient", torch.as_tensor(coefficient, dtype=torch.float64))
        self.channels = self.coefficient.shape[0]

    def radial(self, s, order):
        K = self.coefficient.shape[1]
        out = []
        for d in range(order + 1):
            # d^d/ds^d s^k = k!/(k-d)! s^(k-d)
            terms = [math.factorial(k) / math.factorial(k - d) * s[..., None] ** (k - d) if k >= d else torch.zeros_like(s[..., None])
                     for k in range(K)]
            out.append(torch.cat(terms, -1) @ self.coefficient.to(s).T)
        return torch.stack(out, -1)


# -- the octree ------------------------------------------------------------------------------------------------------
_BITS = 16  # cell coordinates below 2^16 per axis


def _encode(molecule, coords):
    return ((molecule * 2 ** _BITS + coords[:, 0]) * 2 ** _BITS + coords[:, 1]) * 2 ** _BITS + coords[:, 2]


def _find(keys, query):
    """Index of every query in the sorted keys, -1 where absent."""
    where = torch.searchsorted(keys, query).clamp(max=len(keys) - 1)
    return torch.where(keys[where] == query, where, -1)


def _box(radius, device):
    r = torch.arange(-radius, radius + 1, device=device)
    return torch.cartesian_prod(r, r, r)  # (n, 3); offset o has index ((ox + R)(2R + 1) + oy + R)(2R + 1) + oz + R


def _pairs_between(first_a, count_a, first_b, count_b):
    """All (i, j) with i in range(first_a[k], first_a[k] + count_a[k]) and j in the matching range of b, for every k."""
    n = count_a * count_b
    group = torch.repeat_interleave(torch.arange(len(n), device=n.device), n)
    t = torch.arange(int(n.sum()), device=n.device) - (torch.cumsum(n, 0) - n)[group]
    return first_a[group] + t // count_b[group], first_b[group] + t % count_b[group]


def _chebyshev(o):
    return o.abs().amax(-1)


class Tree:
    """Octree of a batch of molecules, rebuilt for every batch (it is cheap and has no parameters).

    pos (N, 3) in Angstrom, batch (N,) molecule index of each atom.  width: finest cell size.  near: cells at most
    this many cells apart (Chebyshev) are neighbours.  top: the top level has at most top + 1 cells per axis."""

    def __init__(self, pos, batch, width=3.0, near=2, top=3):
        pos, batch = pos.detach(), batch.long()
        device = pos.device
        self.n_atoms, self.near = len(pos), near
        molecules = int(batch.max()) + 1
        low = torch.full((molecules, 3), float("inf"), dtype=pos.dtype, device=device)
        low = low.scatter_reduce(0, batch[:, None].expand(-1, 3), pos, "amin")
        finest = torch.floor((pos - low[batch]) / width).long()

        self.levels = []
        while True:
            coords = finest >> len(self.levels)
            keys, cell = torch.unique(_encode(batch, coords), return_inverse=True)
            n = len(keys)
            level = dict(keys=keys, w=width * 2 ** len(self.levels))
            level["coords"] = torch.zeros(n, 3, dtype=torch.long, device=device).index_copy_(0, cell, coords)
            level["molecule"] = torch.zeros(n, dtype=torch.long, device=device).index_copy_(0, cell, batch)
            level["centre"] = low[level["molecule"]] + (level["coords"] + 0.5).to(pos) * level["w"]
            level["cell_of_atom"] = cell
            self.levels.append(level)
            if int(level["coords"].max()) <= top:
                break
        for lower, upper in zip(self.levels[:-1], self.levels[1:]):
            lower["parent"] = _find(upper["keys"], _encode(lower["molecule"], lower["coords"] >> 1))
            assert (lower["parent"] >= 0).all()

        # interaction lists: not neighbours, but the parents are (at the top level: everything that is not a neighbour)
        for depth, level in enumerate(self.levels):
            last = depth == len(self.levels) - 1
            radius = max(top, 2 * near + 1) if last else 2 * near + 1
            box = _box(radius, device)
            target = torch.arange(len(level["keys"]), device=device).repeat_interleave(len(box))
            offset = torch.arange(len(box), device=device).repeat(len(level["keys"]))
            coords = level["coords"][target] + box[offset]
            inside = ((coords >= 0) & (coords < 2 ** _BITS)).all(-1)
            source = torch.full_like(target, -1)
            source[inside] = _find(level["keys"], _encode(level["molecule"][target[inside]], coords[inside]))
            keep = (source >= 0) & (_chebyshev(box[offset]) > near)
            if not last:
                keep &= _chebyshev((coords >> 1) - (level["coords"][target] >> 1)) <= near
            level["box"] = box
            level["target"], level["source"], level["offset"] = target[keep], source[keep], offset[keep]

        # near field: atom pairs in neighbouring finest cells, atoms sorted by cell so that each cell is one range
        level = self.levels[0]
        order = torch.argsort(level["cell_of_atom"], stable=True)
        count = torch.bincount(level["cell_of_atom"], minlength=len(level["keys"]))
        first = torch.cumsum(count, 0) - count
        box = _box(near, device)
        target = torch.arange(len(level["keys"]), device=device).repeat_interleave(len(box))
        coords = level["coords"][target] + box.repeat(len(level["keys"]), 1)
        inside = ((coords >= 0) & (coords < 2 ** _BITS)).all(-1)
        source = torch.full_like(target, -1)
        source[inside] = _find(level["keys"], _encode(level["molecule"][target[inside]], coords[inside]))
        target, source = target[source >= 0], source[source >= 0]
        i, j = _pairs_between(first[target], count[target], first[source], count[source])
        i, j = order[i], order[j]
        self.near_i, self.near_j = i[i != j], j[i != j]

    def __repr__(self):
        cells = [len(level["keys"]) for level in self.levels]
        pairs = [len(level["target"]) for level in self.levels]
        return f"Tree({self.n_atoms} atoms, cells per level {cells}, M2L pairs {pairs}, near pairs {len(self.near_i)})"


def all_pairs(batch):
    """(i, j) for every two different atoms of the same molecule."""
    batch = batch.long()
    order = torch.argsort(batch, stable=True)
    count = torch.bincount(batch)
    first = torch.cumsum(count, 0) - count
    i, j = _pairs_between(first, count, first, count)
    i, j = order[i], order[j]
    return i[i != j], j[i != j]


def neighbours(pos, batch, cutoff):
    """(i, j, distance) for every two different atoms of the same molecule closer than cutoff.  Cost grows with N."""
    tree = Tree(pos, batch, width=cutoff / 2, near=2)  # atoms closer than the cutoff are at most 2 cells apart
    r = (pos[tree.near_i] - pos[tree.near_j]).norm(dim=-1)
    close = r < cutoff
    return tree.near_i[close], tree.near_j[close], r[close]


# -- the sums --------------------------------------------------------------------------------------------------------
def in_pieces(piece, *args):
    """Evaluate one piece of a sum.  In training, its intermediate arrays are not stored but computed again in the
    backward pass: large proteins have millions of pairs, and storing them for every layer would not fit on a GPU."""
    return checkpoint(piece, *args, use_reentrant=False) if torch.is_grad_enabled() else piece(*args)


def pair_sum(pos, i, j, kernel, q, mu=None, field=True, chunk=2 ** 20):
    """Potential (N, C) and field (N, C, 3; None if not wanted) at atoms i from atoms j, exact over the given pairs."""
    def piece(a, b, pos, q, mu):
        d = pos[a] - pos[b]  # (P, 3) from source to target
        G = kernel.radial((d * d).sum(-1) / 2, field + (mu is not None))  # (P, C, order + 1)
        v = q[b] * G[..., 0]  # q phi
        if mu is not None:
            m = mu[b]  # (P, C, 3)
            dm = (m * d[:, None, :]).sum(-1)
            v = v - dm * G[..., 1]  # - mu . grad phi
        V = torch.zeros_like(q).index_add(0, a, v)
        if not field:
            return V, None
        e = -(q[b] * G[..., 1])[..., None] * d[:, None, :]  # - q grad phi
        if mu is not None:
            e = e + m * G[..., 1, None] + (dm * G[..., 2])[..., None] * d[:, None, :]  # + Hessian(phi) mu
        return V, q.new_zeros(*q.shape, 3).index_add(0, a, e)

    V = q.new_zeros(q.shape)
    E = q.new_zeros(*q.shape, 3) if field else None
    for start in range(0, len(i), chunk):
        v, e = in_pieces(piece, i[start:start + chunk], j[start:start + chunk], pos, q, mu)
        V = V + v
        E = E + e if field else None
    return V, E


def direct(pos, batch, kernel, q, mu=None, field=True):
    """The exact N^2 sum over all pairs of each molecule: the reference, and the 'all pairs' model variant."""
    i, j = all_pairs(batch)
    return pair_sum(pos, i, j, kernel, q, mu, field)


def fmm(tree, pos, kernel, q, mu=None, degree=2, field=True, chunk=2 ** 24):
    """Potential (N, C) and field (N, C, 3) of the same sum as `direct`, by the multipole method."""
    p, levels = degree, tree.levels
    on = getattr(kernel, "on", None)
    assert on is None or tree.near * levels[0]["w"] >= on, "the kernel is still switching on in the far field"
    C = q.shape[1]

    # P2M: moments of the finest cells about their centres (a dipole adds mu . grad x^b)
    level = levels[0]
    cell = level["cell_of_atom"]
    x = pos - level["centre"][cell]
    mono = monomials(x, p)  # (N, M)
    grad = monomial_gradients(x, p) if (mu is not None) else None  # (N, M, 3)
    source = q[:, :, None] * mono[:, None, :]
    if mu is not None:
        source = source + torch.einsum("nci,nmi->ncm", mu, grad)
    moments = [pos.new_zeros(len(level["keys"]), C, mono.shape[1]).index_add(0, cell, source)]

    # M2M: shift each cell's moments to its parent's centre and add them up
    shifts = []
    for lower, upper in zip(levels[:-1], levels[1:]):
        S = shift(lower["centre"] - upper["centre"][lower["parent"]], p)  # (n, M, M)
        shifts.append(S)
        moments.append(pos.new_zeros(len(upper["keys"]), C, S.shape[1]).index_add(
            0, lower["parent"], torch.einsum("nab,ncb->nca", S, moments[-1])))

    # M2L: Taylor expansion about each cell's centre of the potential of its interaction list
    expansions = []
    for level, M in zip(levels, moments):
        L = torch.zeros_like(M)
        if len(level["target"]):
            used, which = torch.unique(level["offset"], return_inverse=True)
            # the stored offset points from target to source; the transfer wants target centre - source centre
            T = transfer(kernel, -level["box"][used].to(pos) * level["w"], p)  # (offsets used, C, M, M)
            def piece(target, source, which, T, M):
                return torch.zeros_like(M).index_add(0, target, torch.einsum("pcab,pcb->pca", T[which], M[source]))

            step = max(1, chunk // T[0].numel())  # pairs per piece, so that the gathered matrices stay small
            for start in range(0, len(which), step):
                k = slice(start, start + step)
                L = L + in_pieces(piece, level["target"][k], level["source"][k], which[k], T, M)
        expansions.append(L)

    # L2L: pass each parent's expansion down to its children
    for depth in range(len(levels) - 2, -1, -1):
        parent = expansions[depth + 1][levels[depth]["parent"]]
        expansions[depth] = expansions[depth] + torch.einsum("nab,nca->ncb", shifts[depth], parent)

    # L2P: evaluate at each atom, plus the near field
    L = expansions[0][cell]  # (N, C, M)
    V = torch.einsum("ncm,nm->nc", L, mono)
    V_near, E_near = pair_sum(pos, tree.near_i, tree.near_j, kernel, q, mu, field)
    if not field:
        return V + V_near, None
    E = -torch.einsum("ncm,nmi->nci", L, grad if grad is not None else monomial_gradients(x, p))
    return V + V_near, E + E_near


# -- self-test -------------------------------------------------------------------------------------------------------
def molecule(n, generator, step=1.45, dtype=torch.float64):
    """A random chain of n atoms with bond length `step` and no two atoms closer than 1.1 A: a stand-in molecule."""
    pos = [torch.zeros(3, dtype=dtype)]
    while len(pos) < n:
        branch = pos[torch.randint(max(0, len(pos) - 3), len(pos), (1,), generator=generator).item()]
        trial = branch + step * torch.nn.functional.normalize(torch.randn(3, generator=generator, dtype=dtype), dim=0)
        if min(float((trial - x).norm()) for x in pos) > 1.1:
            pos.append(trial)
    return torch.stack(pos)


def cluster(n, generator, density=0.08, dtype=torch.float64):
    """n atoms at roughly liquid organic density (atoms per A^3) in a cube: a large system for timing."""
    side = (n / density) ** (1 / 3)
    return side * torch.rand(n, 3, generator=generator, dtype=dtype)


def relative(a, b):
    return float(((a - b).norm() / b.norm()).detach())


def random_rotation(generator, dtype=torch.float64):
    Q, R = torch.linalg.qr(torch.randn(3, 3, generator=generator, dtype=dtype))
    Q = Q * torch.sign(torch.diagonal(R))
    return Q * torch.sign(torch.det(Q))


def self_test():
    torch.set_default_dtype(torch.float64)
    gen = torch.Generator().manual_seed(0)
    C = 4
    sizes = [12, 40, 90, 174]
    pos = torch.cat([molecule(n, gen) for n in sizes])
    batch = torch.cat([torch.full((n,), k) for k, n in enumerate(sizes)])
    q = torch.randn(len(pos), C, generator=gen)
    mu = torch.randn(len(pos), C, 3, generator=gen)
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")

    print("radial derivative formula against automatic differentiation (orders 0..6)")
    kernel = RadialKernel(C).requires_grad_(False)
    d = torch.randn(5, 3, generator=gen) * 4
    D = kernel_derivatives(kernel, d, 6)
    worst = 0.0
    fns = [lambda x: kernel(x.norm())]  # (C,)
    for _ in range(6):
        fns.append(torch.func.jacfwd(fns[-1]))
    full = [[fn(x) for x in d] for fn in fns]  # full[k][point]: (C, 3, ..., 3) with k derivative indices
    for g_index, g in enumerate(powers(6)):
        idx = (slice(None),) + (0,) * g[0] + (1,) * g[1] + (2,) * g[2]
        exact = torch.stack([t[idx] for t in full[sum(g)]])  # (points, C)
        worst = max(worst, float((D[:, :, g_index] - exact).abs().max() / exact.abs().max()))
    kernel.requires_grad_(True)
    check("derivatives", worst < 1e-10, f"worst relative error {worst:.1e}")

    print("exactness for polynomial kernels (Taylor series ends, so the multipole method must be exact)")
    tree = Tree(pos, batch, width=2.0, near=1, top=1)
    print(f"  {tree}")
    for p, coefficient in [(1, [[1.0, 0.0]] * C), (2, [[0.3, -1.0, 0.0]] * C), (2, torch.randn(C, 2, generator=gen))]:
        poly = PolynomialKernel(coefficient)
        V0, E0 = direct(pos, batch, poly, q, mu)
        V1, E1 = fmm(tree, pos, poly, q, mu, degree=p)
        field = float((E1 - E0).norm() / E0.norm().clamp(min=1.0))  # a constant kernel has no field
        name = "c0 + c1 r^2" if poly.coefficient[:, 1:].any() else "constant"
        check(f"degree {p}, kernel {name}", max(relative(V1, V0), field) < 1e-11,
              f"potential {relative(V1, V0):.1e}, field {field:.1e}")
    # each pair counted once: with phi = 1 the potential is the total charge of the other atoms of the molecule
    one = PolynomialKernel([[1.0]] * C)
    V1, _ = fmm(tree, pos, one, q, degree=0)
    total = torch.zeros(len(sizes), C).index_add(0, batch, q)[batch] - q
    check("every pair counted exactly once", relative(V1, total) < 1e-12, f"{relative(V1, total):.1e}")

    print("molecules in a batch do not see each other")
    V_all, E_all = fmm(Tree(pos, batch), pos, kernel, q, mu)
    worst = 0.0
    for k in range(len(sizes)):
        m = batch == k
        V_k, E_k = fmm(Tree(pos[m], torch.zeros(int(m.sum()), dtype=torch.long)), pos[m], kernel, q[m], mu[m])
        worst = max(worst, relative(V_all[m], V_k), relative(E_all[m], E_k))
    check("batched = one by one", worst < 1e-12, f"{worst:.1e}")

    print("symmetry: sum q' V(q) = sum q V(q')  (exact, T(-d) = T(d)^T)")
    q2 = torch.randn(len(pos), C, generator=gen)
    tree = Tree(pos, batch)
    a = (q2 * fmm(tree, pos, kernel, q)[0]).sum(0)
    b = (q * fmm(tree, pos, kernel, q2)[0]).sum(0)
    check("reciprocity", float((a - b).abs().max() / a.abs().max()) < 1e-12, f"{float((a - b).abs().max() / a.abs().max()):.1e}")

    print("accuracy against the direct sum, one basis function at a time (charges and dipoles)")
    names = [f"(r^2+{a:g}^2)^-{n}/2" for n, a in RadialKernel.POWERS] + [f"gauss w={w:g}" for w in RadialKernel.GAUSSIANS]
    print(f"  {'kernel':18s} " + "  ".join(f"{f'p={p} near={nr}':>18s}" for p, nr in [(1, 1), (2, 1), (3, 1), (2, 2)]))
    worst_default = 0.0
    for k, name in enumerate(names):
        single = RadialKernel(1)
        with torch.no_grad():
            single.coefficient.zero_()
            single.coefficient[0, k] = 1.0
        V0, E0 = direct(pos, batch, single, q[:, :1], mu[:, :1])
        row = []
        for p, nr in [(1, 1), (2, 1), (3, 1), (2, 2)]:
            V1, E1 = fmm(Tree(pos, batch, near=nr), pos, single, q[:, :1], mu[:, :1], degree=p)
            row.append(f"{relative(V1, V0):8.1e} {relative(E1, E0):8.1e}")
            if (p, nr) == (2, 2):
                worst_default = max(worst_default, relative(V1, V0))
        print(f"  {name:18s} " + "  ".join(row))
    print("  (each entry: relative error of potential, of field)")
    check("default (p=2, near=2) potential within 1e-2", worst_default < 1e-2, f"worst {worst_default:.1e}")

    print("share of atom pairs that go through the multipoles, stand-in molecules of each size")
    for nr in (1, 2):
        row = []
        for k, n in enumerate(sizes):
            m = batch == k
            t = Tree(pos[m], torch.zeros(n, dtype=torch.long), near=nr)
            row.append(f"{n} atoms {1 - len(t.near_i) / (n * (n - 1)):.0%}")
        print(f"  near={nr}:  " + ",  ".join(row))

    print("rotations: the direct sum is invariant; the multipole method up to its truncation error")
    R = random_rotation(gen)
    V0 = fmm(Tree(pos, batch), pos, kernel, q)[0]
    V1 = fmm(Tree(pos @ R.T, batch), pos @ R.T, kernel, q)[0]
    exact = direct(pos, batch, kernel, q)[0]
    check("rotation changes the result no more than the truncation error",
          relative(V1, V0) < 3 * relative(V0, exact) + 1e-12,
          f"change {relative(V1, V0):.1e}, truncation error {relative(V0, exact):.1e}")

    print("kernel switched off at bonded distances (on = 3 A)")
    damped = RadialKernel(C, on=3.0).requires_grad_(False)
    x = pos.clone().requires_grad_()
    V, E = direct(x, batch, damped, q)
    force = -torch.autograd.grad((q * V).sum() / 2, x)[0]
    check("field = - gradient of the energy", relative((q[:, :, None] * E).sum(1), force) < 1e-12,
          f"{relative((q[:, :, None] * E).sum(1), force):.1e}")
    for nr in (1, 2):
        V1 = fmm(Tree(pos, batch, near=nr), pos, damped, q, field=False)[0]
        check(f"multipoles against direct, near={nr}", relative(V1, V) < (5e-2, 1e-2)[nr - 1], f"{relative(V1, V):.1e}")

    print("gradients reach the kernel, charges and dipoles")
    kernel.zero_grad()
    qg, mg = q.clone().requires_grad_(), mu.clone().requires_grad_()
    V, E = fmm(Tree(pos, batch), pos, kernel, qg, mg)
    (V.square().sum() + E.square().sum()).backward()
    ok = all(x is not None and bool(x.abs().sum() > 0) for x in [kernel.coefficient.grad, qg.grad, mg.grad])
    check("backward", ok)

    print("cost against system size (CPU, float32, 16 channels, charges only)")
    torch.set_default_dtype(torch.float32)
    big_kernel = RadialKernel(16).float()
    print(f"  {'atoms':>7s} {'direct s':>9s} {'fmm s':>9s} {'error':>8s}  tree")
    for n in [1000, 2000, 4000, 8000, 16000, 32000]:
        x = cluster(n, gen, dtype=torch.float32)
        b = torch.zeros(n, dtype=torch.long)
        qq = torch.randn(n, 16, generator=gen, dtype=torch.float32)
        with torch.no_grad():
            start = time.perf_counter()
            tree = Tree(x, b)
            V1 = fmm(tree, x, big_kernel, qq)[0]
            t_fmm = time.perf_counter() - start
            if n <= 4000:
                start = time.perf_counter()
                V0 = direct(x, b, big_kernel, qq)[0]
                t_direct, err = time.perf_counter() - start, f"{relative(V1, V0):8.1e}"
            else:
                t_direct, err = float("nan"), "       -"
        print(f"  {n:7d} {t_direct:9.3f} {t_fmm:9.3f} {err}  {tree}")

    print(f"\n{sum(results)}/{len(results)} checks passed")


if __name__ == "__main__":
    self_test()
