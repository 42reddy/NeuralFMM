"""A learned propagator on a quadtree (the fast multipole method with the kernel left to the network).

We want u = G f for sources f in a random medium V.  The model writes G as

    u = uniform-medium propagator          known, exact in a medium with V = const, computed by FFT
      + near correction                    sources in the 3x3 block of 2x2 cells around a site
      + far correction (tree model only)   everything else, through cells of 2, 4, 8, ... sites

near correction:  sum_j K(h_i, h_j, |x_i - x_j|) f_j,   K symmetric, h = what the network knows of the medium
far correction:   the usual fast multipole steps
    P2M   charge and dipole of every cell:  M = (sum f, sum f (y - centre))
    M2L   for each pair of cells in each other's interaction list:  L_c += T M_c'   (T is 3x3, from a network)
    L2P   u(x) += L0 + (x - centre) . L1  for the cell holding x, at every level
The network sees each cell through a summary of the medium (average of its children, from the bottom up).
Every piece is linear in f.  T and K are symmetrised, so G(x,y) = G(y,x) as it must be for -laplacian + V.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def lattice_k2(L, like):
    k = 2 * torch.pi * torch.fft.fftfreq(L, dtype=like.dtype, device=like.device)
    return 4 - 2 * torch.cos(k)[:, None] - 2 * torch.cos(k)[None, :]


def levels(L):
    """Cell sizes 2, 4, ... up to the level whose parents are all neighbours of each other."""
    K = 1
    while L / 2 ** (K + 1) > 3:
        K += 1
    return [2**l for l in range(1, K + 1)]


def interaction_list(n):
    """Pairs of cells on an n x n periodic grid: parents are neighbours (or equal), the cells themselves are not."""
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
    found = np.concatenate(found)
    found = found[np.argsort(found[:, 2] ** 2 + found[:, 3] ** 2, kind="stable")]  # nearest image first
    _, first = np.unique(found[:, 0] * n * n + found[:, 1], return_index=True)
    return found[first]  # target, source, dx, dy


def check_coverage(L):
    """Every pair of sites is counted exactly once: near block + interaction lists of all levels = all L*L sites."""
    total = np.full(L * L, 36)  # near block: 3x3 cells of 2x2 sites
    for s in levels(L):
        n = L // s
        pairs = interaction_list(n)
        count = np.bincount(pairs[:, 0], minlength=n * n) * s * s
        cell = np.arange(L)[:, None] // s * n + np.arange(L)[None, :] // s
        total += count[cell].reshape(-1)
    return bool((total == L * L).all())


def mlp(n_in, hidden, n_out, zero=False):
    net = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_out))
    if zero:
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net


def rbf(r, top, n=8):
    centres = torch.linspace(0, top, n, device=r.device)
    return torch.exp(-((r[..., None] - centres) ** 2) / (2 * (top / n) ** 2))


class Propagator(nn.Module):
    def __init__(self, far=True, width=32, summary=16, near_hidden=32):
        super().__init__()
        self.far, self.width, self.summary_width = far, width, summary
        self.shift = nn.Parameter(torch.tensor(0.0))  # effective mass of the uniform medium relative to exp(mean log V)
        self.encoder = nn.ModuleList([nn.Conv2d(2, width, 3), nn.Conv2d(width, width, 3), nn.Conv2d(width, width, 3), nn.Conv2d(width, width, 3)])
        self.near = mlp(2 * width + 8, near_hidden, 1, zero=True)
        if far:
            self.to_summary = nn.Linear(width, summary)
            self.coarsen = mlp(summary, summary, summary)
            self.transfer = mlp(2 * summary + 2 + 8 + 2, 32, 9, zero=True)
        self._lists, self._masks = {}, {}

    # -- the medium ------------------------------------------------------------------------------------------
    def embed(self, V):
        logV = V.log()
        mean = logV.mean(dim=(1, 2), keepdim=True)
        x = torch.stack([(logV - mean), mean.expand_as(logV) / 5], dim=1)
        for k, conv in enumerate(self.encoder):
            x = conv(F.pad(x, (1, 1, 1, 1), mode="circular"))
            x = F.silu(x) if k < len(self.encoder) - 1 else x
        return x, mean[:, 0, 0]

    def window_masks(self, L, device):
        """Which of the 7x7 offsets around a site lie in the 3x3 block of 2x2 cells around it."""
        if (L, device) not in self._masks:
            ix = torch.arange(L, device=device) % 2
            offsets = torch.arange(-3, 4, device=device)
            along = ((offsets[None] >= -2 - ix[:, None]) & (offsets[None] <= 3 - ix[:, None])).float()  # (L, 7)
            self._masks[(L, device)] = along
        return self._masks[(L, device)]

    # -- the model -------------------------------------------------------------------------------------------
    def forward(self, V, f):
        """V: (batch, L, L) positive.  f: (batch, sources, L, L).  Returns u of the same shape as f."""
        B, S, L, _ = f.shape
        h, mean_log = self.embed(V)
        m2 = torch.exp(mean_log + self.shift)[:, None, None]
        G0 = torch.fft.ifft2(1 / (lattice_k2(L, V) + m2)).real  # uniform-medium propagator from the origin
        u = torch.fft.ifft2(torch.fft.fft2(f) / (lattice_k2(L, V) + m2)[:, None]).real
        u = u + self.near_correction(h, f, G0)
        if self.far:
            u = u + self.far_correction(h, V, f, G0)
        return u

    def near_correction(self, h, f, G0):
        B, S, L, _ = f.shape
        along = self.window_masks(L, f.device)  # (L, 7)
        out = torch.zeros_like(f)
        for ox in range(-3, 4):
            for oy in range(-3, 4):
                weight = (along[:, ox + 3][:, None] * along[:, oy + 3][None])  # (L, L): is this pair in the near block?
                h_j = torch.roll(h, shifts=(-ox, -oy), dims=(2, 3))
                r = torch.full((1,), float(np.hypot(ox, oy)), device=f.device).expand(B, L, L)
                x = torch.cat([(h + h_j).permute(0, 2, 3, 1), (h * h_j).permute(0, 2, 3, 1), rbf(r, 5.0)], dim=3)
                k = self.near(x)[..., 0] * G0[:, ox % L, oy % L][:, None, None] * weight
                out = out + k[:, None] * torch.roll(f, shifts=(-ox, -oy), dims=(2, 3))
        return out

    def far_correction(self, h, V, f, G0):
        B, S, L, _ = f.shape
        out = torch.zeros_like(f)
        summary = self.to_summary(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        ix = torch.arange(L, device=f.device)
        for level, s in enumerate(levels(L), start=1):
            n = L // s
            summary = F.avg_pool2d(summary, 2)
            summary = summary + self.coarsen(summary.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            size_over_xi = torch.log(s * F.avg_pool2d(V[:, None], s).sqrt())  # (B, 1, n, n): how big is the cell compared to the screening length
            # P2M: charge and dipole of each cell
            rel = ((ix % s) - (s - 1) / 2) / (s / 2)  # position in the cell, -1..1
            moments = torch.stack([f, f * rel[:, None], f * rel[None, :]], dim=2)  # (B, S, 3, L, L)
            moments = F.avg_pool2d(moments.reshape(B, S * 3, L, L), s).reshape(B, S, 3, n * n) * s * s
            # M2L
            if (n, f.device) not in self._lists:
                pairs = torch.as_tensor(interaction_list(n), device=f.device)
                self._lists[(n, f.device)] = pairs
            t, src, dx, dy = self._lists[(n, f.device)].unbind(1)
            cell = summary.flatten(2).transpose(1, 2)  # (B, n*n, summary)
            q = size_over_xi.flatten(2).transpose(1, 2)  # (B, n*n, 1)
            r = torch.hypot(dx.float(), dy.float())
            direction = torch.stack([dx.float(), dy.float()], dim=1) / r[:, None]

            def transfer(a, b, sign):
                x = torch.cat([cell[:, a], cell[:, b], q[:, a], q[:, b], rbf(r, 5.0).expand(B, -1, -1),
                               (sign * direction).expand(B, -1, -1)], dim=2)
                return self.transfer(x).reshape(B, -1, 3, 3)

            T = 0.5 * (transfer(t, src, 1) + transfer(src, t, -1).transpose(2, 3))  # reciprocity
            T = T * G0[:, (dx * s) % L, (dy * s) % L][:, :, None, None]  # in units of the uniform-medium propagator
            incoming = torch.einsum("bpij,bsjp->bsip", T, moments[..., src])
            local = torch.zeros_like(moments).index_add(3, t, incoming).reshape(B, S, 3, n, n)
            # L2P
            local = local.repeat_interleave(s, dim=3).repeat_interleave(s, dim=4)
            out = out + local[:, :, 0] + local[:, :, 1] * rel[:, None] + local[:, :, 2] * rel[None, :]
        return out


if __name__ == "__main__":
    for L in (16, 32, 64, 128, 256, 512):
        print(L, "levels", levels(L), "every pair counted once:", check_coverage(L))
