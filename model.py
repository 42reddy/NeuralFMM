"""A fast multipole method for Gauss's law in a medium, -div(eps grad phi) = rho, with the medium's effect learned.

The model is linear in the charges rho and nonlinear in the medium eps.  Networks only ever look at eps; what they
produce acts on rho through ordinary FMM arithmetic.

    phi = Coulomb * rho / eps_eff            uniform medium, exact, one FFT                    (no learning)
        + near correction                    pairs in the 3x3 block of 2x2 cells around a site  (learned kernel)
        + far correction                     everything else, through cells of 2, 4, 8, ... sites

The far correction is the 2D FMM up to quadrupoles (order p = 2: weights 1, u, u^2 with u = x + iy the position in
the cell, five real numbers), with two learned changes:

  dressing   P2M and L2P use the weights of u + chi(x) instead of u, plus a learned quadrupole shift.  The charge
             weight stays 1 (Gauss's law: the medium cannot change a charge seen from far away); the medium only shifts
             where the charge seems to sit (chi, the homogenisation corrector, learned per level) and how it is spread.
             The same weights are used for P2M and L2P, so G(x, y) = G(y, x).
  transfer   M2L = Coulomb transfer / eps_eff + a learned 5x5 matrix that sees the medium around and between the two
             cells (tree model only; symmetrised so that reciprocity holds).

The baseline already contains the full uniform-medium interaction, so the far correction is
    (dressed weights) (Coulomb + learned transfer) (dressed moments)  -  (bare weights) Coulomb (bare moments).
Every learned piece is measured from its value in a uniform medium, so for constant eps all corrections vanish and the
model is exactly the lattice Coulomb potential / eps.

Models:
    local     baseline + near correction in a (2 reach + 1)^2 window.  No far field.
    dressed   baseline + near + far field with dressing only: the transfer stays Coulomb.
    tree      dressed + learned transfer.
    FNO       (separate class) a Fourier neural operator on the same baseline: global, but not structured.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


# -- lattice and tree --------------------------------------------------------------------------------------------
def lattice_k2(L, like):
    k = 2 * torch.pi * torch.fft.fftfreq(L, dtype=like.dtype, device=like.device)
    return 4 - 2 * torch.cos(k)[:, None] - 2 * torch.cos(k)[None, :]


def coulomb(rho):
    """Lattice Coulomb potential (eps = 1) by FFT; the k = 0 mode is dropped (neutral box, phi of mean 0)."""
    k2 = lattice_k2(rho.shape[-1], rho)
    gain = torch.where(k2 > 0, 1 / k2, torch.zeros_like(k2))
    return torch.fft.ifft2(torch.fft.fft2(rho) * gain).real


def levels(L):
    """Cell sizes 2, 4, ... up to the level whose parents are all neighbours of each other."""
    K = 1
    while L / 2 ** (K + 1) > 3:
        K += 1
    return [2**l for l in range(1, K + 1)]


def interaction_list(n):
    """Pairs of cells on an n x n periodic grid: parents are neighbours (or equal), the cells themselves are not.
    Returns rows (target, source, dx, dy) with source = target + (dx, dy) for the nearest periodic image, and a weight.
    On small grids two images can be equally near (dx = +2 and -2 on a 4 x 4 grid): both are kept with weight 1/2,
    so that the pair (a, b) and the pair (b, a) mirror each other and reciprocity holds."""
    ring = lambda a, b, m: np.minimum((a - b) % m, (b - a) % m)
    c = np.arange(n)
    cx, cy = np.meshgrid(c, c, indexing="ij")
    half = max(n // 2, 1)
    found = []
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            sx, sy = (cx + dx) % n, (cy + dy) % n
            parents_touch = (ring(cx // 2, sx // 2, half) <= 1) & (ring(cy // 2, sy // 2, half) <= 1)
            touch = (ring(cx, sx, n) <= 1) & (ring(cy, sy, n) <= 1)
            keep = parents_touch & ~touch
            found.append(np.stack([(cx * n + cy)[keep], (sx * n + sy)[keep], np.full(keep.sum(), dx), np.full(keep.sum(), dy)], axis=1))
    found = np.unique(np.concatenate(found), axis=0)
    pair = found[:, 0].astype(np.int64) * n * n + found[:, 1]
    r2 = found[:, 2] ** 2 + found[:, 3] ** 2
    _, which = np.unique(pair, return_inverse=True)
    nearest = np.full(which.max() + 1, np.inf)
    np.minimum.at(nearest, which, r2)
    keep = r2 == nearest[which]
    found, which = found[keep], which[keep]
    weight = 1.0 / np.bincount(which)[which]
    return found, weight


def check_coverage(L):
    """Every pair of sites is counted exactly once: near block + interaction lists of all levels = all L*L sites."""
    total = np.full(L * L, 36.0)  # near block: 3x3 cells of 2x2 sites
    for s in levels(L):
        n = L // s
        pairs, weight = interaction_list(n)
        count = np.bincount(pairs[:, 0], weights=weight, minlength=n * n) * s * s
        cell = np.arange(L)[:, None] // s * n + np.arange(L)[None, :] // s
        total += count[cell].reshape(-1)
    return bool(np.allclose(total, L * L))


# -- multipoles in 2D: complex powers of the position in the cell ------------------------------------------------------
DEGREE = [0, 1, 1, 2, 2]  # weights 1, Re u, Im u, Re u^2, Im u^2
REAL, IMAG = {0: 0, 1: 1, 2: 3}, {1: 2, 2: 4}


def harmonic(ux, uy, order):
    """The weights of a point at u = ux + i uy: 1, Re u, Im u (, Re u^2, Im u^2)."""
    w = [torch.ones_like(ux), ux, uy]
    if order == 2:
        w += [ux * ux - uy * uy, 2 * ux * uy]
    return torch.stack(w, -3)


def coulomb_transfer(d, order=2):
    """M2L in a uniform medium (eps = 1), d = target centre - source centre (P, 2) in sites.  Returns (P, n, n).

    G = -Re log(z) / 2 pi with z = d + u - v (u at the target, v at the source, both complex).  Expanding,
        log(d + u - v) = log d + sum_{k>=1} (-1)^(k+1) (u - v)^k / (k d^k),
    and the coefficient of u^a v^b (a, b <= order) is c_ab = (-1)^(k+1) C(k, a) (-1)^b / (k d^k), k = a + b.
    In real weights, Re[c A B] = c_r (A_r B_r - A_i B_i) - c_i (A_r B_i + A_i B_r).  T(-d) = T(d)^T: reciprocity."""
    n = 1 + 2 * order
    z = torch.complex(d[:, 0], d[:, 1])
    T = torch.zeros(len(d), n, n, dtype=d.dtype, device=d.device)
    for a in range(order + 1):
        for b in range(order + 1):
            k = a + b
            c = torch.log(z) if k == 0 else (-1) ** (k + 1) * math.comb(k, a) * (-1) ** b / (k * z**k)
            cr, ci = c.real, c.imag
            T[:, REAL[a], REAL[b]] += cr
            if b:
                T[:, REAL[a], IMAG[b]] -= ci
            if a:
                T[:, IMAG[a], REAL[b]] -= ci
            if a and b:
                T[:, IMAG[a], IMAG[b]] -= cr
    return -T / (2 * math.pi)


# -- small networks ------------------------------------------------------------------------------------------------
def pointwise(n_in, hidden, n_out, zero=False):
    """The same small network at every site (1x1 convolutions)."""
    net = nn.Sequential(nn.Conv2d(n_in, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, n_out, 1))
    if zero:
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net


def mlp(n_in, hidden, n_out, zero=False):
    net = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_out))
    if zero:
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net


def rbf(r, top=5.0, n=8):
    centres = torch.linspace(0, top, n, device=r.device, dtype=r.dtype)
    return torch.exp(-((r[..., None] - centres) ** 2) / (2 * (top / n) ** 2))


def periodic(conv, x):
    return conv(F.pad(x, (1, 1, 1, 1), mode="circular"))


def normalise(eps):
    """ln eps minus its mean, and the geometric mean: phi(c eps) = phi(eps) / c is then handled exactly."""
    log_eps = eps.log()
    mean = log_eps.mean(dim=(1, 2), keepdim=True)
    return log_eps - mean, torch.exp(mean)[:, None]


# -- the model -------------------------------------------------------------------------------------------------------
class FMM(nn.Module):
    def __init__(self, kind="tree", width=32, hidden=32, rank=4, basis=16, reach=12, context=16, order=2):
        super().__init__()
        assert kind in ("local", "dressed", "tree")
        self.kind, self.rank, self.order = kind, rank, order
        self.far = kind != "local"
        self.n = 1 + 2 * order  # multipole weights per cell
        # how much the lattice (harmonic-mean faces) lowers eps_eff below the geometric mean; 0 for a uniform medium
        self.lattice_bias = nn.Parameter(torch.tensor(0.0))
        self.encoder = nn.ModuleList([nn.Conv2d(1, width, 3)] + [nn.Conv2d(width, width, 3) for _ in range(3)])
        # near correction for j = i + o, symmetric by construction:
        #     K(i, j) = f(i, o) + f(j, -o)  +  sum_c sign_c a_c(i, o) a_c(j, -o)
        # with f and a written in a learned basis of the offsets:  f(i, o) = sum_m p_m(i) E_m(o), and the same for a.
        # The number of parameters then hardly grows with the window, so a wide local model costs no extra parameters.
        half = 3 if self.far else reach
        self.offsets = [(ox, oy) for ox in range(-half, half + 1) for oy in range(-half, half + 1)]
        self.register_buffer("opposite", torch.tensor([self.offsets.index((-ox, -oy)) for ox, oy in self.offsets]))
        self.basis = basis
        self.table = nn.Parameter(torch.randn(len(self.offsets), basis) / math.sqrt(basis))
        self.near = pointwise(width, hidden, (1 + rank) * basis)
        nn.init.zeros_(self.near[-1].bias)
        with torch.no_grad():
            self.near[-1].weight[:basis].zero_()  # f starts at zero
            self.near[-1].weight[basis:].normal_(std=0.02)  # a starts small but not zero (zero is a saddle for a product)
        self.register_buffer("sign", torch.tensor([(-1.0) ** c for c in range(rank)]))
        if self.far:
            self.coarsen = pointwise(width, width, width)
            self.corrector = pointwise(2 * width, hidden, self.n - 1, zero=True)  # shift of u, and of u^2 (order 2)
        if kind == "tree":
            self.context = nn.Conv2d(width, context, 3)
            self.transfer = mlp(2 * context + 2 + 8, hidden, self.n * self.n, zero=True)
        self._lists, self._masks, self._index = {}, {}, {}

    # -- the medium ------------------------------------------------------------------------------------------------
    def embed(self, g):
        """Features of the medium at every site.  g = ln eps - mean: (B, L, L).  A uniform medium is g = 0."""
        x = g[:, None]
        for k, conv in enumerate(self.encoder):
            x = periodic(conv, x)
            x = F.silu(x) if k < len(self.encoder) - 1 else x
        return x

    def uniform(self, like):
        """The features of a uniform medium (a 1 x 1 map: they are the same everywhere)."""
        return self.embed(torch.zeros(1, 1, 1, dtype=like.dtype, device=like.device))

    # -- the model -----------------------------------------------------------------------------------------------
    def forward(self, eps, rho):
        """eps: (B, L, L) positive.  rho: (B, S, L, L), each set neutral.  Returns phi (B, S, L, L) of mean zero."""
        g, geometric = normalise(eps)
        roughness = ((g - torch.roll(g, 1, 1)) ** 2 + (g - torch.roll(g, 1, 2)) ** 2).mean(dim=(1, 2)) / 2
        eps_eff = torch.exp(self.lattice_bias * roughness)[:, None, None, None]
        h, h0 = self.embed(g), self.uniform(g)
        phi = coulomb(rho) + self.near_correction(h, h0, rho)
        if self.far:
            phi = phi + self.far_correction(h, h0, rho)
        phi = phi / eps_eff
        phi = phi - phi.mean(dim=(-2, -1), keepdim=True)
        return phi / geometric

    # -- near field ----------------------------------------------------------------------------------------------
    def block_masks(self, L, device):
        """(offsets, L*L): is site i + o in the 3x3 block of 2x2 cells around site i?  (All ones for the local model.)"""
        if (L, device) not in self._masks:
            if self.far:
                ix = torch.arange(L, device=device) % 2
                inside = lambda o: ((o >= -2 - ix) & (o <= 3 - ix)).float()  # (L,)
                m = torch.stack([inside(ox)[:, None] * inside(oy)[None, :] for ox, oy in self.offsets])
            else:
                m = torch.ones(len(self.offsets), L, L, device=device)
            self._masks[(L, device)] = m.reshape(len(self.offsets), L * L)
        return self._masks[(L, device)]

    def neighbours(self, L, device):
        """(offsets, L*L): the flat index of site i + o (periodic)."""
        if (L, device) not in self._index:
            x = torch.arange(L, device=device)
            self._index[(L, device)] = torch.stack([(((x[:, None] + ox) % L) * L + (x[None, :] + oy) % L).reshape(-1)
                                                    for ox, oy in self.offsets])
        return self._index[(L, device)]

    def near_chunk(self, p, p0, own_basis, other_basis, index, mask, rho):
        """The near correction from the offsets of one chunk.  p: (B, 1 + rank, basis, N), rho: (B, S, N)."""
        B, S, N = rho.shape
        C = len(index)
        own = torch.einsum("brmn,cm->bcrn", p, own_basis)  # f and a at site i, for offset o
        other = torch.einsum("brmn,cm->bcrn", p, other_basis)  # f and a at every site, for offset -o ...
        other = torch.gather(other, 3, index[None, :, None, :].expand(B, C, other.shape[2], N))  # ... read at j = i + o
        own0 = torch.einsum("rm,cm->cr", p0, own_basis)
        other0 = torch.einsum("rm,cm->cr", p0, other_basis)
        K = (own[:, :, 0] + other[:, :, 0] - (own0[:, 0] + other0[:, 0])[None, :, None]
             + (self.sign[None, None, :, None] * own[:, :, 1:] * other[:, :, 1:]).sum(2)
             - (self.sign * own0[:, 1:] * other0[:, 1:]).sum(1)[None, :, None]) * mask
        rho_j = torch.gather(rho[:, :, None].expand(B, S, C, N), 3, index[None, None].expand(B, S, C, N))
        return (K[:, None] * rho_j).sum(2)

    def near_correction(self, h, h0, rho, chunk=64):
        B, S, L, _ = rho.shape
        N, R1 = L * L, 1 + self.rank
        p = self.near(h).reshape(B, R1, self.basis, N)
        p0 = self.near(h0).reshape(R1, self.basis)
        index, masks = self.neighbours(L, rho.device), self.block_masks(L, rho.device)
        flat = rho.reshape(B, S, N)
        out = torch.zeros_like(flat)
        for start in range(0, len(self.offsets), chunk):
            ks = slice(start, start + chunk)
            args = (p, p0, self.table[ks], self.table[self.opposite[ks]], index[ks], masks[ks], flat)
            if torch.is_grad_enabled():
                out = out + checkpoint(self.near_chunk, *args, use_reentrant=False)  # recompute instead of storing
            else:
                out = out + self.near_chunk(*args)
        return out.reshape(B, S, L, L)

    # -- far field -----------------------------------------------------------------------------------------------
    def far_correction(self, h, h0, rho):
        B, S, L, _ = rho.shape
        n_w = self.n
        out = torch.zeros_like(rho)
        rel = torch.arange(L, device=rho.device, dtype=rho.dtype)
        c, c0 = h, h0
        for s in levels(L):
            n = L // s
            c = F.avg_pool2d(c, 2)
            c, c0 = c + self.coarsen(c), c0 + self.coarsen(c0)
            # dressing: where each charge seems to sit, and how it is spread, seen from cells of size s
            up = c.repeat_interleave(s, -2).repeat_interleave(s, -1)
            shift = self.corrector(torch.cat([h, up], 1)) - self.corrector(torch.cat([h0, c0], 1))  # (B, n_w - 1, L, L)
            u = (rel % s) - (s - 1) / 2  # position in the cell, in sites
            ux, uy = u[:, None].expand(L, L), u[None, :].expand(L, L)
            bare = harmonic(ux, uy, self.order)  # (n_w, L, L)
            dressed = harmonic(ux + shift[:, 0], uy + shift[:, 1], self.order)  # (B, n_w, L, L)
            if self.order == 2:
                dressed = dressed + torch.cat([torch.zeros_like(shift[:, :3]), s * shift[:, 2:]], 1)
            # P2M
            moments = lambda w: F.avg_pool2d((rho[:, :, None] * w[:, None]).reshape(B, S * n_w, L, L), s).reshape(B, S, n_w, n * n) * s * s
            Md, Mb = moments(dressed), moments(bare[None].expand(B, -1, -1, -1))
            # M2L
            if (n, rho.device) not in self._lists:
                pairs, weight = interaction_list(n)
                self._lists[(n, rho.device)] = (torch.as_tensor(pairs, device=rho.device), torch.as_tensor(weight, device=rho.device))
            pairs, weight = self._lists[(n, rho.device)]
            t, src, dx, dy = pairs.unbind(1)
            d = -torch.stack([dx, dy], 1).to(rho.dtype) * s  # target centre - source centre
            T0 = coulomb_transfer(d, self.order)  # (P, n_w, n_w)
            Td = T0[None].expand(B, -1, -1, -1)
            if self.kind == "tree":
                Td = Td + self.learned_transfer(c, c0, t, src, d, s)
            w = weight.to(rho.dtype)[None, :, None, None]
            gather = lambda T, M: torch.zeros_like(M).index_add(3, t, torch.einsum("bpij,bsjp->bsip", T * w, M[..., src]))
            Ld, Lb = gather(Td, Md), gather(T0[None].expand(B, -1, -1, -1), Mb)
            # L2P
            expand = lambda Lc: Lc.reshape(B, S, n_w, n, n).repeat_interleave(s, -2).repeat_interleave(s, -1)
            out = out + (dressed[:, None] * expand(Ld)).sum(2) - (bare[None, None] * expand(Lb)).sum(2)
        return out

    def learned_transfer(self, c, c0, t, src, d, s):
        """A correction to M2L from the medium around both cells; the context convolution lets each cell see its
        neighbours at this level, which covers the medium between the two cells.  T(a, b) = T(b, a)^T."""
        k = periodic(self.context, c).flatten(2).transpose(1, 2)  # (B, cells, context)
        k0 = periodic(self.context, c0).flatten(2).transpose(1, 2)[:, 0]  # (1, context)
        r = d.norm(dim=1)
        unit = d / r[:, None]
        cells = rbf(r / s)  # distance in cells (2 to 4.3), the same at every level
        degree = torch.tensor(DEGREE[: self.n], dtype=r.dtype, device=r.device)
        scale = r[:, None, None] ** -(degree[:, None] + degree[None, :]) / (2 * math.pi)  # sizes of the Coulomb terms
        P, n_w = len(r), self.n

        def net(ka, kb, direction):
            m = ka.shape[0]
            x = torch.cat([ka, kb, direction.expand(m, P, 2), cells.expand(m, P, 8)], 2)
            return self.transfer(x).reshape(m, P, n_w, n_w)

        sym = lambda ka, kb: 0.5 * (net(ka, kb, unit[None]) + net(kb, ka, -unit[None]).transpose(2, 3))
        k0p = k0[:, None].expand(1, P, -1)
        return (sym(k[:, t], k[:, src]) - sym(k0p, k0p)) * scale[None]


# -- a standard neural operator, for comparison ------------------------------------------------------------------------
class SpectralConv(nn.Module):
    """Multiply the lowest `modes` x `modes` Fourier modes (both signs of kx) by learned complex matrices."""

    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        scale = 1 / (width * width)
        self.low = nn.Parameter(scale * torch.randn(width, width, modes, modes, 2))
        self.high = nn.Parameter(scale * torch.randn(width, width, modes, modes, 2))

    def forward(self, x):
        L, m = x.shape[-1], self.modes
        X = torch.fft.rfft2(x)
        out = torch.zeros(x.shape[0], self.low.shape[1], L, L // 2 + 1, dtype=X.dtype, device=x.device)
        out[:, :, :m, :m] = torch.einsum("nixy,ioxy->noxy", X[:, :, :m, :m], torch.view_as_complex(self.low))
        out[:, :, -m:, :m] = torch.einsum("nixy,ioxy->noxy", X[:, :, -m:, :m], torch.view_as_complex(self.high))
        return torch.fft.irfft2(out, s=(L, L))


class FNO(nn.Module):
    """Fourier neural operator (Li et al. 2021) on the same footing as the other models: it sees ln eps, the charges
    and the uniform-medium Coulomb potential, and adds a correction to that potential.  Global reach, but nonlinear in
    rho, not symmetric, and its Fourier modes are tied to the size of the box."""

    def __init__(self, width=32, modes=12, layers=4):
        super().__init__()
        self.lift = nn.Conv2d(3, width, 1)
        self.spectral = nn.ModuleList([SpectralConv(width, modes) for _ in range(layers)])
        self.mix = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.project = pointwise(width, 2 * width, 1, zero=True)

    def forward(self, eps, rho):
        g, geometric = normalise(eps)
        B, S, L, _ = rho.shape
        phi0 = coulomb(rho)
        x = torch.stack([g[:, None].expand(B, S, L, L), rho, phi0], 2).reshape(B * S, 3, L, L)
        x = self.lift(x)
        for k, (spectral, mix) in enumerate(zip(self.spectral, self.mix)):
            x = spectral(x) + mix(x)
            x = F.gelu(x) if k < len(self.spectral) - 1 else x
        phi = phi0 + self.project(x).reshape(B, S, L, L)
        phi = phi - phi.mean(dim=(-2, -1), keepdim=True)
        return phi / geometric


# -- quick self-test (small, runs on a laptop) -----------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    for L in (16, 32, 64, 128, 256, 512):
        assert check_coverage(L), L
    print("coverage: every pair of sites counted once for L = 16 ... 512")

    # the Coulomb transfer against the exact potential, for points inside two cells 2 to 3 cells apart
    for order in (1, 2):
        worst = 0.0
        for s in (2, 8, 32):
            d = torch.tensor([[2.0 * s, 1.0 * s], [-3.0 * s, 0.0], [0.0, 2.0 * s], [2.0 * s, -2.0 * s]], dtype=torch.float64)
            u, v = (torch.rand(2, 4, 2, dtype=torch.float64) - 0.5) * s
            T = coulomb_transfer(d, order)
            weights = lambda a: harmonic(a[:, 0, None, None], a[:, 1, None, None], order)[:, :, 0, 0]  # (P, n)
            w, m = weights(u), weights(v)
            approx = torch.einsum("pi,pij,pj->p", w, T, m)
            exact = -torch.log((d + u - v).norm(dim=1)) / (2 * math.pi)
            worst = max(worst, float((approx - exact).abs().max() / exact.abs().max()))
        sym = float((coulomb_transfer(d, order) - coulomb_transfer(-d, order).transpose(1, 2)).abs().max())
        print(f"Coulomb transfer, order {order}: worst relative error {worst:.1e}, T(d) - T(-d)^T = {sym:.1e}")

    L = 64
    eps = torch.exp(1.5 * torch.randn(2, L, L, dtype=torch.float64))
    rho = torch.zeros(2, 3, L * L, dtype=torch.float64)
    for b in range(2):
        for s in range(3):
            where = torch.randperm(L * L)[:16]
            rho[b, s, where[:8]], rho[b, s, where[8:]] = 1.0, -1.0
    rho = rho.reshape(2, 3, L, L)
    for name, net in [("local", FMM("local")), ("dressed", FMM("dressed")), ("tree", FMM("tree")), ("FNO", FNO(16, 8))]:
        net = net.double()
        with torch.no_grad():  # switch on every learned piece, so the checks are not trivially passed
            for p in net.parameters():
                p.add_(0.05 * torch.randn_like(p))
            phi = net(eps, rho)
            symmetric = float(((rho[:, 0] * phi[:, 1]).sum() - (rho[:, 1] * phi[:, 0]).sum()).abs() / (rho[:, 0] * phi[:, 1]).sum().abs())
            linear = float((net(eps, 2 * rho[:, :1] - 3 * rho[:, 1:2]) - (2 * phi[:, :1] - 3 * phi[:, 1:2])).abs().max() / phi.abs().max())
            flat = torch.full((1, L, L), 2.5, dtype=torch.float64)
            classical = float((net(flat, rho[:1]) - coulomb(rho[:1]) / 2.5).abs().max() / (coulomb(rho[:1]) / 2.5).abs().max())
        params = sum(p.numel() for p in net.parameters())
        print(f"{name:8s} {params:8d} parameters   asymmetry {symmetric:.1e}   nonlinearity {linear:.1e}   uniform medium vs Coulomb/eps {classical:.1e}")
