"""A fast multipole method for Gauss's law in a medium, -div(eps grad phi) = rho, with the medium's effect learned.

The model is linear in the charges rho and nonlinear in the medium eps.  Networks only ever look at eps; what they
produce acts on rho through ordinary FMM arithmetic.

    phi = Coulomb * rho / eps_eff            uniform medium, exact, one FFT                    (no learning)
        + near correction                    pairs in the 3x3 block of 2x2 cells around a site  (learned kernel)
        + far correction                     everything else, through cells of 2, 4, 8, ... sites

The far correction is the FMM with charge-and-dipole cells (p = 1), with two learned changes:

  dressing   P2M and L2P use the weights (1, u + chi(x)) instead of (1, u), u = position in the cell.  The charge
             weight stays 1 (Gauss's law: the medium cannot change a charge seen from far away); the medium only shifts
             where the charge seems to sit (chi, the homogenisation corrector, learned per level).  The same weights are
             used for P2M and L2P, so G(x, y) = G(y, x).
  transfer   M2L = Coulomb transfer / eps_eff + a learned 3x3 matrix that sees the medium around and between the two
             cells (tree model only; symmetrised so that reciprocity holds).

The baseline already contains the full uniform-medium interaction, so the far correction is
    (dressed weights) (Coulomb + learned transfer) (dressed moments)  -  (bare weights) Coulomb (bare moments).
Every learned piece is measured from its value in a uniform medium, so for constant eps all corrections vanish and the
model is exactly the lattice Coulomb potential / eps.

Three models with the same skeleton:
    local     baseline + near correction in a wider window (half-width `reach`).  No far field.
    dressed   baseline + near + far field with dressing only: the transfer stays Coulomb.
    tree      dressed + learned transfer.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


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
    pair = found[:, 0] * n * n + found[:, 1]
    r2 = found[:, 2] ** 2 + found[:, 3] ** 2
    nearest = np.full(n**4, np.inf)
    np.minimum.at(nearest, pair, r2)
    found = found[r2 == nearest[pair]]
    pair = found[:, 0] * n * n + found[:, 1]
    weight = 1.0 / np.bincount(pair, minlength=n**4)[pair]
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


def coulomb_transfer(d):
    """M2L for charge-and-dipole cells in a uniform medium (eps = 1), d = target centre - source centre in sites.

    G(d + u - v) = G + g.u - g.v - u.H.v + ...   with G = -log|d| / 2 pi, g = grad G, H = grad grad G.
    In the weights (1, u) at the target and moments (1, v) at the source this is [[G, -g], [g, -H]]."""
    r2 = (d**2).sum(-1)
    G = -0.5 * torch.log(r2) / (2 * math.pi)
    g = -d / (2 * math.pi * r2[:, None])
    eye = torch.eye(2, dtype=d.dtype, device=d.device)
    H = -(eye * r2[:, None, None] - 2 * d[:, :, None] * d[:, None, :]) / (2 * math.pi * r2[:, None, None] ** 2)
    T = torch.zeros(len(d), 3, 3, dtype=d.dtype, device=d.device)
    T[:, 0, 0], T[:, 0, 1:], T[:, 1:, 0], T[:, 1:, 1:] = G, -g, g, -H
    return T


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


# -- the model -------------------------------------------------------------------------------------------------------
class FMM(nn.Module):
    def __init__(self, kind="tree", width=32, hidden=32, rank=4, reach=5, context=16):
        super().__init__()
        assert kind in ("local", "dressed", "tree")
        self.kind, self.rank = kind, rank
        self.far = kind != "local"
        # how much the lattice (harmonic-mean faces) lowers eps_eff below the geometric mean; 0 for a uniform medium
        self.lattice_bias = nn.Parameter(torch.tensor(0.0))
        self.encoder = nn.ModuleList([nn.Conv2d(1, width, 3)] + [nn.Conv2d(width, width, 3) for _ in range(3)])
        # near correction for j = i + o, symmetric by construction:
        #     K(i, j) = f(i, o) + f(j, -o)  +  sum_c sign_c a_c(i, o) a_c(j, -o)
        # the first part is linear in the network output, so learning starts at once from zero; the product part
        # adds what depends jointly on both sites.
        half = 3 if self.far else reach
        self.offsets = [(ox, oy) for ox in range(-half, half + 1) for oy in range(-half, half + 1)]
        self.opposite = [self.offsets.index((-ox, -oy)) for ox, oy in self.offsets]
        O = len(self.offsets)
        self.near = pointwise(width, hidden, O * (1 + rank))
        nn.init.zeros_(self.near[-1].bias)
        with torch.no_grad():
            self.near[-1].weight[:O].zero_()  # f starts at zero
            self.near[-1].weight[O:].normal_(std=0.02)  # a starts small but not zero (zero is a saddle for a product)
        self.register_buffer("sign", torch.tensor([(-1.0) ** c for c in range(rank)]))
        if self.far:
            self.coarsen = pointwise(width, width, width)
            self.corrector = pointwise(2 * width, hidden, 2, zero=True)
        if kind == "tree":
            self.context = nn.Conv2d(width, context, 3)
            self.transfer = mlp(2 * context + 2 + 8, hidden, 9, zero=True)
        self._lists, self._masks = {}, {}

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
        log_eps = eps.log()
        mean = log_eps.mean(dim=(1, 2), keepdim=True)
        g = log_eps - mean  # eps / geometric mean; phi(c eps) = phi(eps) / c is handled exactly by the last line
        roughness = ((g - torch.roll(g, 1, 1)) ** 2 + (g - torch.roll(g, 1, 2)) ** 2).mean(dim=(1, 2)) / 2
        eps_eff = torch.exp(self.lattice_bias * roughness)[:, None, None, None]
        h, h0 = self.embed(g), self.uniform(g)
        phi = coulomb(rho) + self.near_correction(h, h0, rho)
        if self.far:
            phi = phi + self.far_correction(h, h0, rho)
        phi = phi / eps_eff
        phi = phi - phi.mean(dim=(-2, -1), keepdim=True)
        return phi / torch.exp(mean)[:, None]

    def block_masks(self, L, device):
        """(offsets, L, L): is site i + o in the 3x3 block of 2x2 cells around site i?  (All ones for the local model.)"""
        if (L, device) not in self._masks:
            if self.far:
                ix = torch.arange(L, device=device) % 2
                inside = lambda o: ((o >= -2 - ix) & (o <= 3 - ix)).float()  # (L,)
                m = torch.stack([inside(ox)[:, None] * inside(oy)[None, :] for ox, oy in self.offsets])
            else:
                m = torch.ones(len(self.offsets), L, L, device=device)
            self._masks[(L, device)] = m
        return self._masks[(L, device)]

    def near_correction(self, h, h0, rho):
        B, S, L, _ = rho.shape
        O, R = len(self.offsets), self.rank
        out_h, out_0 = self.near(h), self.near(h0)
        f, a = out_h[:, :O], out_h[:, O:].reshape(B, O, R, L, L)
        f0, a0 = out_0[:, :O, 0, 0], out_0[:, O:, 0, 0].reshape(1, O, R)
        masks = self.block_masks(L, rho.device)
        out = torch.zeros_like(rho)
        for k, (ox, oy) in enumerate(self.offsets):
            q = self.opposite[k]
            shift = lambda x: torch.roll(x, shifts=(-ox, -oy), dims=(-2, -1))  # value at j = i + o, seen from site i
            K = (f[:, k] + shift(f[:, q]) - f0[:, k, None, None] - f0[:, q, None, None]
                 + (self.sign[:, None, None] * a[:, k] * shift(a[:, q])).sum(1)
                 - (self.sign * a0[:, k] * a0[:, q]).sum(1)[:, None, None])
            out = out + (K * masks[k])[:, None] * torch.roll(rho, shifts=(-ox, -oy), dims=(-2, -1))
        return out

    def far_correction(self, h, h0, rho):
        B, S, L, _ = rho.shape
        out = torch.zeros_like(rho)
        rel = torch.arange(L, device=rho.device, dtype=rho.dtype)
        c, c0 = h, h0
        for s in levels(L):
            n = L // s
            c = F.avg_pool2d(c, 2)
            c, c0 = c + self.coarsen(c), c0 + self.coarsen(c0)
            # dressing: where each charge seems to sit, seen from cells of size s (in sites)
            up = c.repeat_interleave(s, -2).repeat_interleave(s, -1)
            chi = self.corrector(torch.cat([h, up], 1)) - self.corrector(torch.cat([h0, c0], 1))  # (B, 2, L, L)
            u = (rel % s) - (s - 1) / 2  # position in the cell
            bare = torch.stack([torch.ones(L, L, dtype=rho.dtype, device=rho.device), u[:, None].expand(L, L), u[None, :].expand(L, L)])
            dressed = bare[None] + torch.cat([torch.zeros_like(chi[:, :1]), chi], 1)  # (B, 3, L, L); charge weight stays 1
            # P2M
            moments = lambda w: F.avg_pool2d((rho[:, :, None] * w[:, None]).reshape(B, S * 3, L, L), s).reshape(B, S, 3, n * n) * s * s
            Md, Mb = moments(dressed), moments(bare[None].expand(B, -1, -1, -1))
            # M2L
            if (n, rho.device) not in self._lists:
                pairs, weight = interaction_list(n)
                self._lists[(n, rho.device)] = (torch.as_tensor(pairs, device=rho.device), torch.as_tensor(weight, device=rho.device))
            pairs, weight = self._lists[(n, rho.device)]
            t, src, dx, dy = pairs.unbind(1)
            d = -torch.stack([dx, dy], 1).to(rho.dtype) * s  # target centre - source centre
            T0 = coulomb_transfer(d)  # (P, 3, 3)
            Td = T0[None].expand(B, -1, -1, -1)
            if self.kind == "tree":
                Td = Td + self.learned_transfer(c, c0, t, src, d, s)
            w = weight.to(rho.dtype)[None, :, None, None]
            gather = lambda T, M: torch.zeros_like(M).index_add(3, t, torch.einsum("bpij,bsjp->bsip", T * w, M[..., src]))
            Ld, Lb = gather(Td, Md), gather(T0[None].expand(B, -1, -1, -1), Mb)
            # L2P
            expand = lambda Lc: Lc.reshape(B, S, 3, n, n).repeat_interleave(s, -2).repeat_interleave(s, -1)
            out = out + (dressed[:, None] * expand(Ld)).sum(2) - (bare[None, None] * expand(Lb)).sum(2)
        return out

    def learned_transfer(self, c, c0, t, src, d, s):
        """A 3x3 correction to M2L from the medium around both cells; the context convolution lets each cell see its
        neighbours at this level, which covers the medium between the two cells.  T(a, b) = T(b, a)^T."""
        k = periodic(self.context, c).flatten(2).transpose(1, 2)  # (B, cells, context)
        k0 = periodic(self.context, c0).flatten(2).transpose(1, 2)[:, 0]  # (1, context)
        r = d.norm(dim=1)
        unit = d / r[:, None]
        cells = rbf(r / s)  # distance in cells (2 to 4.3), the same at every level
        shape = torch.stack([r.new_ones(len(r)), 1 / r, 1 / r], 1)
        scale = (shape[:, :, None] * shape[:, None, :]) / (2 * math.pi)  # sizes of G, g, H
        P = len(r)

        def net(ka, kb, direction):
            n = ka.shape[0]
            x = torch.cat([ka, kb, direction.expand(n, P, 2), cells.expand(n, P, 8)], 2)
            return self.transfer(x).reshape(n, P, 3, 3)

        sym = lambda ka, kb: 0.5 * (net(ka, kb, unit[None]) + net(kb, ka, -unit[None]).transpose(2, 3))
        k0p = k0[:, None].expand(1, len(r), -1)
        return (sym(k[:, t], k[:, src]) - sym(k0p, k0p)) * scale[None]


# -- quick self-test (small, runs on a laptop) -----------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    for L in (16, 32, 64, 128, 256, 512):
        assert check_coverage(L), L
    print("coverage: every pair of sites counted once for L = 16 ... 512")
    L = 64
    eps = torch.exp(1.5 * torch.randn(2, L, L, dtype=torch.float64))
    rho = torch.zeros(2, 3, L * L, dtype=torch.float64)
    for b in range(2):
        for s in range(3):
            where = torch.randperm(L * L)[:16]
            rho[b, s, where[:8]], rho[b, s, where[8:]] = 1.0, -1.0
    rho = rho.reshape(2, 3, L, L)
    for kind in ("local", "dressed", "tree"):
        net = FMM(kind).double()
        with torch.no_grad():  # switch on every learned piece, so the checks are not trivially passed
            for p in net.parameters():
                p.add_(0.05 * torch.randn_like(p))
            phi = net(eps, rho)
            symmetric = float(((rho[:, 0] * phi[:, 1]).sum() - (rho[:, 1] * phi[:, 0]).sum()).abs() / (rho[:, 0] * phi[:, 1]).sum().abs())
            linear = float((net(eps, 2 * rho[:, :1] - 3 * rho[:, 1:2]) - (2 * phi[:, :1] - 3 * phi[:, 1:2])).abs().max() / phi.abs().max())
            flat = torch.full((1, L, L), 2.5, dtype=torch.float64)
            classical = float((net(flat, rho[:1]) - coulomb(rho[:1]) / 2.5).abs().max() / (coulomb(rho[:1]) / 2.5).abs().max())
        params = sum(p.numel() for p in net.parameters())
        print(f"{kind:8s} {params:7d} parameters   asymmetry {symmetric:.1e}   nonlinearity {linear:.1e}   uniform medium vs Coulomb/eps {classical:.1e}")
