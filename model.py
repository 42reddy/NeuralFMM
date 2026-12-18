"""A fast multipole method for Stokes flow in a suspension, with the particles' effect learned.

The model maps point forces f to the velocity u (both 2-vectors on the faces of a MAC lattice).  It is linear in f and
nonlinear in the suspension mu.  Networks only ever look at mu; what they produce acts on f through FMM arithmetic.

    u = Oseen f / mu_eff                     particle-free fluid, exact, one FFT; mu_eff learned from phi (Einstein)
      + near correction                      pairs in the 3x3 block of 2x2 cells around a site  (learned 2x2 kernel)
      + far correction                       everything else, through cells of 2, 4, 8, ... sites

The far correction is a 2D Stokes FMM in Cartesian multipoles up to second order: per force component, the weights
1, x, y, x^2, xy, y^2 of the position in the cell (12 numbers per cell: total force, force dipole = stresslet + rotlet
+ the force's spread, and second moments).  M2L is the Taylor expansion of the Stokeslet
    G(r) = (-log|r| I + r r^T / |r|^2) / (4 pi),
with two learned changes:

  dressing   P2M and L2P use learned weights: each force seems to sit somewhere else (a shift per force component)
             and to carry extra higher moments, including cross terms between components (a force on a rigid particle
             is passed to the fluid as a force plus a stresslet and a rotlet).  The total-force weight stays exactly 1:
             a force-free particle cannot change the total force seen from far away (momentum is conserved).  The same
             weights are used for P2M and L2P, so G(x, y) = G(y, x)^T.
  transfer   M2L = Stokeslet transfer + a learned 12 x 12 matrix that sees the suspension around and between the two
             cells (tree model only; symmetrised so that reciprocity holds).

Every learned piece is measured from its value in a particle-free fluid, so for constant mu all corrections vanish and
the model is exactly the lattice Oseen tensor / mu.

Models:
    local     baseline + near correction in a (2 reach + 1)^2 window.  No far field.
    dressed   baseline + near + far field with dressing only: the transfer stays the Stokeslet.
    tree      dressed + learned transfer.
    FNO       (separate class) a Fourier neural operator on the same baseline: global, but not structured.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import jacfwd, vmap
from torch.utils.checkpoint import checkpoint


# -- lattice and tree --------------------------------------------------------------------------------------------
def lattice_k2(L, like):
    k = 2 * torch.pi * torch.fft.fftfreq(L, dtype=like.dtype, device=like.device)
    return 4 - 2 * torch.cos(k)[:, None] - 2 * torch.cos(k)[None, :]


def velocity(psi):
    return torch.stack([psi - torch.roll(psi, 1, -1), -(psi - torch.roll(psi, 1, -2))], -3)


def curl_t(f):
    fx, fy = f[..., 0, :, :], f[..., 1, :, :]
    return (fx - torch.roll(fx, -1, -1)) - (fy - torch.roll(fy, -1, -2))


def oseen(f):
    """Lattice Oseen tensor (mu = 1) applied to f (..., 2, L, L), by FFT on the stream function (as in medium.py)."""
    k2 = lattice_k2(f.shape[-1], f)
    gain = torch.where(k2 > 0, 1 / k2**2, torch.zeros_like(k2))
    return velocity(torch.fft.ifft2(torch.fft.fft2(curl_t(f)) * gain).real)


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


# -- Cartesian multipoles and the Stokeslet --------------------------------------------------------------------------
POWERS = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]  # x^a y^b
DEGREE = [a + b for a, b in POWERS]
M = len(POWERS)  # weights per force component; a cell carries 2 M numbers
FACE = [(0.5, 0.0), (0.0, 0.5)]  # where u_x and u_y sit relative to their site


def monomials(x, y):
    """(..., L, L) positions -> (..., M, L, L) weights 1, x, y, x^2, xy, y^2."""
    return torch.stack([torch.ones_like(x), x, y, x * x, x * y, y * y], -3)


def stokeslet(r):
    """The 2D Stokeslet for mu = 1, r: (2,) -> (2, 2)."""
    r2 = (r * r).sum()
    return (-0.5 * torch.log(r2) * torch.eye(2, dtype=r.dtype, device=r.device) + torch.outer(r, r) / r2) / (4 * math.pi)


_DERIVATIVES = [stokeslet]
for _ in range(4):
    _DERIVATIVES.append(jacfwd(_DERIVATIVES[-1]))


def stokes_transfer(d):
    """M2L in a particle-free fluid, d = target centre - source centre (P, 2) in sites.  Returns (P, 2M, 2M), rows
    (component a, weight alpha) at the target, columns (component b, weight beta) at the source.

    G(d + u - v) = sum_gamma d^gamma G(d) (u - v)^gamma / gamma!, and (u - v)^gamma / gamma! = sum_{alpha + beta = gamma}
    u^alpha (-v)^beta / (alpha! beta!), so T[(a, alpha), (b, beta)] = d^(alpha+beta) G_ab(d) (-1)^|beta| / (alpha! beta!).
    G is even and symmetric, so T(-d) = T(d)^T: reciprocity."""
    D = [vmap(fn)(d) for fn in _DERIVATIVES]  # D[k]: (P, 2, 2, 2, ..., 2) with k derivative indices
    T = torch.zeros(len(d), 2, M, 2, M, dtype=d.dtype, device=d.device)
    for ia, (ax, ay) in enumerate(POWERS):
        for ib, (bx, by) in enumerate(POWERS):
            gx, gy = ax + bx, ay + by
            value = D[gx + gy][(slice(None),) * 3 + (0,) * gx + (1,) * gy]  # (P, 2, 2)
            factor = (-1) ** (bx + by) / (math.factorial(ax) * math.factorial(ay) * math.factorial(bx) * math.factorial(by))
            T[:, :, ia, :, ib] = value * factor
    return T.reshape(len(d), 2 * M, 2 * M)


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
    pad = conv.dilation[0] * (conv.kernel_size[0] // 2)
    return conv(F.pad(x, (pad, pad, pad, pad), mode="circular"))


def normalise(mu):
    """ln(mu / mu_fluid) and mu_fluid (the smallest mu): u(c mu) = u(mu) / c is then handled exactly."""
    fluid = mu.amin(dim=(1, 2), keepdim=True)
    return (mu / fluid).log(), fluid[:, None, None]


def describe(g):
    """What the networks see at each site: how solid (0 fluid .. 1 rigid) and the log viscosity.  (B, 2, L, L)."""
    return torch.stack([1 - torch.exp(-g), g / 8], 1)


def solid_fraction(g):
    return (1 - torch.exp(-g)).mean(dim=(1, 2))


# -- the model -------------------------------------------------------------------------------------------------------
class FMM(nn.Module):
    def __init__(self, kind="tree", width=32, hidden=32, rank=4, basis=16, reach=12, context=16):
        super().__init__()
        assert kind in ("local", "dressed", "tree")
        self.kind, self.rank = kind, rank
        self.far = kind != "local"
        self.n = 2 * M  # multipole weights per cell
        # mu_eff = 1 + phi softplus(c0 + c1 phi + c2 phi^2): Einstein (2) at small phi, learned beyond; 1 with no particles
        self.einstein = nn.Parameter(torch.tensor([math.log(math.e**2 - 1), 0.0, 0.0]))
        # dilated convolutions: each site sees 31 x 31 sites around it, more than the largest particle
        dilations = [1, 2, 4, 8]
        self.encoder = nn.ModuleList([nn.Conv2d(2 if k == 0 else width, width, 3, dilation=d) for k, d in enumerate(dilations)])
        # near correction for j = i + o, a 2x2 matrix, symmetric by construction (K_ab(i, j) = K_ba(j, i)):
        #     K_ab(i, j) = f_ab(i, o) + f_ba(j, -o)  +  sum_c sign_c a_ca(i, o) a_cb(j, -o)
        # with f and a written in a learned basis of the offsets:  f(i, o) = sum_m p_m(i) E_m(o), and the same for a.
        half = 3 if self.far else reach
        self.offsets = [(ox, oy) for ox in range(-half, half + 1) for oy in range(-half, half + 1)]
        self.register_buffer("opposite", torch.tensor([self.offsets.index((-ox, -oy)) for ox, oy in self.offsets]))
        self.basis = basis
        self.table = nn.Parameter(torch.randn(len(self.offsets), basis) / math.sqrt(basis))
        self.parts = 4 + 2 * rank  # f_ab (4) and a_ca (2 rank)
        self.near = pointwise(width, hidden, self.parts * basis)
        nn.init.zeros_(self.near[-1].bias)
        with torch.no_grad():
            self.near[-1].weight[: 4 * basis].zero_()  # f starts at zero
            self.near[-1].weight[4 * basis:].normal_(std=0.02)  # a starts small but not zero (zero is a saddle for a product)
        self.register_buffer("sign", torch.tensor([(-1.0) ** c for c in range(rank)]))
        if self.far:
            self.coarsen = pointwise(width, width, width)
            # per force component: a shift of its position (2) and extra higher weights for both components (2 x (M - 1))
            self.corrector = pointwise(2 * width, hidden, 2 * (2 + 2 * (M - 1)), zero=True)
        if kind == "tree":
            self.context = nn.Conv2d(width, context, 3)
            self.transfer = mlp(2 * context + 2 + 8, hidden, self.n * self.n, zero=True)
        self._lists, self._masks, self._index, self._transfers = {}, {}, {}, {}

    # -- the suspension ----------------------------------------------------------------------------------------------
    def embed(self, g):
        """Features at every site.  g = ln(mu / mu_fluid): (B, L, L).  A particle-free fluid is g = 0."""
        x = describe(g)
        for k, conv in enumerate(self.encoder):
            x = periodic(conv, x)
            x = F.silu(x) if k < len(self.encoder) - 1 else x
        return x

    def uniform(self, like):
        """The features of a particle-free fluid (a 1 x 1 map: they are the same everywhere)."""
        return self.embed(torch.zeros(1, 17, 17, dtype=like.dtype, device=like.device))[..., :1, :1]

    def viscosity(self, g):
        phi = solid_fraction(g)
        c = self.einstein
        return 1 + phi * F.softplus(c[0] + c[1] * phi + c[2] * phi * phi)

    # -- the model -----------------------------------------------------------------------------------------------
    def forward(self, mu, f):
        """mu: (B, L, L) positive.  f: (B, S, 2, L, L).  Returns u (B, S, 2, L, L), mean zero.
        In a periodic box a net force is balanced by a uniform one (the solver never sees the mean of f), so the mean
        is taken off f as well as u: G = P K P, symmetric."""
        g, fluid = normalise(mu)
        f = f - f.mean(dim=(-2, -1), keepdim=True)
        h, h0 = self.embed(g), self.uniform(g)
        u = oseen(f) + self.near_correction(h, h0, f)
        if self.far:
            u = u + self.far_correction(h, h0, f)
        u = u / self.viscosity(g)[:, None, None, None, None]
        u = u - u.mean(dim=(-2, -1), keepdim=True)
        return u / fluid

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

    def kernel(self, own, other):
        """2x2 near kernels from the coefficients at i (offset o) and at j (offset -o): (..., parts, N) -> (..., 2, 2, N)."""
        shape = own.shape[:-2]
        f_own = own[..., :4, :].reshape(*shape, 2, 2, -1)
        f_other = other[..., :4, :].reshape(*shape, 2, 2, -1).transpose(-3, -2)
        a_own = own[..., 4:, :].reshape(*shape, self.rank, 2, 1, -1)
        a_other = other[..., 4:, :].reshape(*shape, self.rank, 1, 2, -1)
        sign = self.sign.reshape(self.rank, 1, 1, 1)
        return f_own + f_other + (sign * a_own * a_other).sum(-4)

    def near_chunk(self, p, p0, own_basis, other_basis, index, mask, f):
        """The near correction from the offsets of one chunk.  p: (B, parts, basis, N), f: (B, S, 2, N)."""
        B, S, _, N = f.shape
        C = len(index)
        own = torch.einsum("brmn,cm->bcrn", p, own_basis)  # coefficients at site i, for offset o
        other = torch.einsum("brmn,cm->bcrn", p, other_basis)  # at every site, for offset -o ...
        other = torch.gather(other, 3, index[None, :, None, :].expand(B, C, self.parts, N))  # ... read at j = i + o
        own0 = torch.einsum("rm,cm->cr", p0, own_basis)[..., None]
        other0 = torch.einsum("rm,cm->cr", p0, other_basis)[..., None]
        K = (self.kernel(own, other) - self.kernel(own0, other0)[None]) * mask[None, :, None, None, :]  # (B, C, 2, 2, N)
        f_j = f[..., index]  # (B, S, 2, C, N)
        return torch.einsum("bcazn,bszcn->bsan", K, f_j)

    def near_correction(self, h, h0, f, chunk=32):
        B, S, _, L, _ = f.shape
        N = L * L
        p = self.near(h).reshape(B, self.parts, self.basis, N)
        p0 = self.near(h0).reshape(self.parts, self.basis)
        index, masks = self.neighbours(L, f.device), self.block_masks(L, f.device)
        flat = f.reshape(B, S, 2, N)
        out = torch.zeros_like(flat)
        for start in range(0, len(self.offsets), chunk):
            ks = slice(start, start + chunk)
            args = (p, p0, self.table[ks], self.table[self.opposite[ks]], index[ks], masks[ks], flat)
            if torch.is_grad_enabled():
                out = out + checkpoint(self.near_chunk, *args, use_reentrant=False)  # recompute instead of storing
            else:
                out = out + self.near_chunk(*args)
        return out.reshape(B, S, 2, L, L)

    # -- far field -----------------------------------------------------------------------------------------------
    def weights(self, shift, extra, s, L, like):
        """Bare and dressed P2M / L2P weights at level s: (2, 2M, L, L) and (B, 2, 2M, L, L), [component, (c, weight)]."""
        rel = (torch.arange(L, device=like.device, dtype=like.dtype) % s) - (s - 1) / 2  # position in the cell
        eye = torch.eye(2, dtype=like.dtype, device=like.device)[:, :, None, None, None]
        bare, dressed = [], []
        for b, (ox, oy) in enumerate(FACE):
            x, y = (rel + ox)[:, None].expand(L, L), (rel + oy)[None, :].expand(L, L)
            bare.append(monomials(x, y))
            dressed.append(monomials(x + shift[:, b, 0], y + shift[:, b, 1]))
        bare = (eye * torch.stack(bare)[:, None]).reshape(2, 2 * M, L, L)  # only (c = b)
        dressed = eye[None] * torch.stack(dressed, 1)[:, :, None]  # (B, 2, 2, M, L, L)
        size = torch.tensor([float(s) ** k for k in DEGREE[1:]], dtype=like.dtype, device=like.device)[:, None, None]
        dressed = dressed + F.pad(extra * size, (0, 0, 0, 0, 1, 0))  # total-force weight stays exactly 1
        return bare, dressed.reshape(-1, 2, 2 * M, L, L)

    def far_correction(self, h, h0, f):
        B, S, _, L, _ = f.shape
        n_w = self.n
        out = torch.zeros_like(f)
        c, c0 = h, h0
        for s in levels(L):
            n = L // s
            c = F.avg_pool2d(c, 2)
            c, c0 = c + self.coarsen(c), c0 + self.coarsen(c0)
            # dressing: where each force seems to sit, and what it carries, seen from cells of size s
            up = c.repeat_interleave(s, -2).repeat_interleave(s, -1)
            corr = self.corrector(torch.cat([h, up], 1)) - self.corrector(torch.cat([h0, c0], 1))
            shift = corr[:, :4].reshape(B, 2, 2, L, L)  # [component, (x, y)], in sites
            extra = corr[:, 4:].reshape(B, 2, 2, M - 1, L, L)  # [component, component, weight 1..]
            bare, dressed = self.weights(shift, extra, s, L, f)
            # P2M
            def moments(W):  # W: (B or 1, 2, 2M, L, L)
                m = torch.einsum("bszij,bzkij->bskij", f, W.expand(B, -1, -1, -1, -1))
                return F.avg_pool2d(m.reshape(B, S * n_w, L, L), s).reshape(B, S, n_w, n * n) * s * s
            Md, Mb = moments(dressed), moments(bare[None])
            # M2L
            key = (n, s, f.device, f.dtype)
            if key not in self._transfers:
                pairs, weight = interaction_list(n)
                pairs = torch.as_tensor(pairs, device=f.device)
                d = -pairs[:, 2:].to(torch.float64) * s  # target centre - source centre
                T0 = stokes_transfer(d).to(f.dtype)
                self._transfers[key] = (pairs, torch.as_tensor(weight, device=f.device, dtype=f.dtype), d.to(f.dtype), T0)
            pairs, weight, d, T0 = self._transfers[key]
            t, src = pairs[:, 0], pairs[:, 1]
            Td = T0[None].expand(B, -1, -1, -1)
            if self.kind == "tree":
                Td = Td + self.learned_transfer(c, c0, t, src, d, s)
            w = weight[None, :, None, None]
            gather = lambda T, Mo: torch.zeros_like(Mo).index_add(3, t, torch.einsum("bpij,bsjp->bsip", T * w, Mo[..., src]))
            Ld, Lb = gather(Td, Md), gather(T0[None].expand(B, -1, -1, -1), Mb)
            # L2P
            expand = lambda Lc: Lc.reshape(B, S, n_w, n, n).repeat_interleave(s, -2).repeat_interleave(s, -1)
            out = out + torch.einsum("bakij,bskij->bsaij", dressed, expand(Ld)) - torch.einsum("akij,bskij->bsaij", bare, expand(Lb))
        return out

    def learned_transfer(self, c, c0, t, src, d, s):
        """A correction to M2L from the suspension around both cells; the context convolution lets each cell see its
        neighbours at this level, which covers what lies between the two cells.  T(a, b) = T(b, a)^T."""
        k = periodic(self.context, c).flatten(2).transpose(1, 2)  # (B, cells, context)
        k0 = periodic(self.context, c0.expand(-1, -1, 3, 3))[..., :1, :1].flatten(2).transpose(1, 2)[:, 0]  # (1, context)
        r = d.norm(dim=1)
        unit = d / r[:, None]
        cells = rbf(r / s)  # distance in cells (2 to 4.3), the same at every level
        degree = torch.tensor(DEGREE * 2, dtype=r.dtype, device=r.device)
        scale = r[:, None, None] ** -(degree[:, None] + degree[None, :]) / (4 * math.pi)  # sizes of the Stokeslet terms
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
    """Fourier neural operator (Li et al. 2021) on the same footing as the other models: it sees the suspension, the
    forces and the Oseen velocity / Einstein viscosity, and adds a correction to that velocity.  Global reach, but
    nonlinear in f, not symmetric, and its Fourier modes are tied to the size of the box."""

    def __init__(self, width=32, modes=12, layers=4):
        super().__init__()
        self.lift = nn.Conv2d(6, width, 1)
        self.spectral = nn.ModuleList([SpectralConv(width, modes) for _ in range(layers)])
        self.mix = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.project = pointwise(width, 2 * width, 2, zero=True)

    def forward(self, mu, f):
        g, fluid = normalise(mu)
        B, S, _, L, _ = f.shape
        f = f - f.mean(dim=(-2, -1), keepdim=True)
        u0 = oseen(f) / (1 + 2 * solid_fraction(g))[:, None, None, None, None]
        x = torch.cat([describe(g)[:, None].expand(B, S, 2, L, L), f, u0], 2).reshape(B * S, 6, L, L)
        x = self.lift(x)
        for k, (spectral, mix) in enumerate(zip(self.spectral, self.mix)):
            x = spectral(x) + mix(x)
            x = F.gelu(x) if k < len(self.spectral) - 1 else x
        u = u0 + self.project(x).reshape(B, S, 2, L, L)
        u = u - u.mean(dim=(-2, -1), keepdim=True)
        return u / fluid


# -- quick self-test (small, runs on a laptop) -----------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    for L in (16, 32, 64, 128, 256, 512):
        assert check_coverage(L), L
    print("coverage: every pair of sites counted once for L = 16 ... 512")

    # the Stokeslet transfer against the exact Stokeslet, for points inside two cells 2 to 3 cells apart
    worst = 0.0
    for s in (2, 8, 32):
        d = torch.tensor([[2.0 * s, 1.0 * s], [-3.0 * s, 0.0], [0.0, 2.0 * s], [2.0 * s, -2.0 * s]], dtype=torch.float64)
        u, v = (torch.rand(2, 4, 2, dtype=torch.float64) - 0.5) * s
        T = stokes_transfer(d).reshape(4, 2, M, 2, M)
        w = lambda a: monomials(a[:, 0, None, None], a[:, 1, None, None])[:, :, 0, 0]  # (P, M)
        approx = torch.einsum("pi,paibj,pj->pab", w(u), T, w(v))
        exact = vmap(stokeslet)(d + u - v)
        worst = max(worst, float((approx - exact).abs().max() / exact.abs().max()))
    sym = float((stokes_transfer(d) - stokes_transfer(-d).transpose(1, 2)).abs().max())
    print(f"Stokeslet transfer: worst relative error {worst:.1e}, T(d) - T(-d)^T = {sym:.1e}")

    # the lattice Oseen tensor against the Stokeslet, far from the force (checks the units of the far field)
    L = 1024
    f = torch.zeros(1, 2, L, L, dtype=torch.float64)
    f[0, 0, 0, 0] = 1.0
    u = oseen(f)[0]
    # u_x at distance 16 and 32 along the force and across it: both differences are -log 2 / (4 pi) in the continuum
    along, across = float(u[0, 32, 0] - u[0, 16, 0]), float(u[0, 0, 32] - u[0, 0, 16])
    print(f"lattice Oseen vs Stokeslet: u_x(32) - u_x(16) along {along:.5f}, across {across:.5f}, "
          f"continuum {-math.log(2) / (4 * math.pi):.5f}")

    L = 64
    mu = torch.where(torch.rand(2, L, L) < 0.3, 1000.0, 1.0).double()
    f = torch.randn(2, 3, 2, L, L, dtype=torch.float64)
    for name, net in [("local", FMM("local")), ("dressed", FMM("dressed")), ("tree", FMM("tree")), ("FNO", FNO(16, 8))]:
        net = net.double()
        with torch.no_grad():  # switch on every learned piece, so the checks are not trivially passed
            for p in net.parameters():
                p.add_(0.05 * torch.randn_like(p))
            u = net(mu, f)
            symmetric = float(((f[:, 0] * u[:, 1]).sum() - (f[:, 1] * u[:, 0]).sum()).abs() / (f[:, 0] * u[:, 1]).sum().abs())
            linear = float((net(mu, 2 * f[:, :1] - 3 * f[:, 1:2]) - (2 * u[:, :1] - 3 * u[:, 1:2])).abs().max() / u.abs().max())
            flat = torch.full((1, L, L), 2.5, dtype=torch.float64)
            exact = oseen(f[:1]) / 2.5
            classical = float((net(flat, f[:1]) - exact).abs().max() / exact.abs().max())
        params = sum(p.numel() for p in net.parameters())
        print(f"{name:8s} {params:8d} parameters   asymmetry {symmetric:.1e}   nonlinearity {linear:.1e}   fluid vs Oseen/mu {classical:.1e}")
