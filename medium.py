"""A particle diffusing in a random medium.

A random walker hops between the sites of a square lattice and is killed at site x at rate V(x).
Put sources f(x) on the lattice; the density of walkers is u, with

        (-laplacian + V) u = f          on an L x L periodic lattice,   u = G f,   G = (-laplacian + V)^-1.

G(x,y) is the propagator from y to x.  In a uniform medium V = m^2 it decays as exp(-m r): xi = 1/m is the
screening length.  In a random medium there is no formula for G.  The same equation is the imaginary-time
Schroedinger equation in a random potential, and the correlation function of a Gaussian field with random mass.

    python medium.py check          is the solver right?  compare with a Brownian-walker simulation
    python medium.py make           simulate the data sets in data/
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(8)
XI = [2, 4, 8, 16, 32, 64]  # screening lengths in lattice units: the dial
SIGMA = 1.2  # V = V0 exp(sigma g) with g unit-variance Gaussian: how strongly the medium fluctuates


def lattice_k2(L, dtype=torch.float64):
    k = 2 * torch.pi * torch.fft.fftfreq(L, dtype=dtype)
    return 4 - 2 * torch.cos(k)[:, None] - 2 * torch.cos(k)[None, :]


def medium(L, xi, beta, gen):
    """V(x): log-normal, with fluctuations on every scale (power spectrum k^-beta), mean 1/xi^2."""
    white = torch.randn(L, L, generator=gen, dtype=torch.float64)
    amplitude = (lattice_k2(L) + (2 * torch.pi / L) ** 2) ** (-beta / 4)
    g = torch.fft.ifft2(torch.fft.fft2(white) * amplitude).real
    g = (g - g.mean()) / g.std()
    return torch.exp(SIGMA * g - SIGMA**2 / 2) / xi**2


def apply(V, u):
    hops = torch.roll(u, 1, -1) + torch.roll(u, -1, -1) + torch.roll(u, 1, -2) + torch.roll(u, -1, -2)
    return 4 * u - hops + V * u


def solve(V, f, tol=1e-9, maxit=10000):
    """u = (-laplacian + V)^-1 f by conjugate gradients, preconditioned with the uniform medium."""
    gain = 1 / (lattice_k2(V.shape[-1]) + V.mean())
    precondition = lambda r: torch.fft.ifft2(torch.fft.fft2(r) * gain).real
    inner = lambda a, b: (a * b).sum(dim=(-2, -1), keepdim=True)
    u = precondition(f)
    r = f - apply(V, u)
    z = precondition(r)
    p, rz = z.clone(), inner(r, z)
    for step in range(maxit):
        if (inner(r, r) / inner(f, f)).sqrt().max() < tol:
            break
        Ap = apply(V, p)
        alpha = rz / inner(p, Ap)
        u, r = u + alpha * p, r - alpha * Ap
        z = precondition(r)
        rz_new = inner(r, z)
        p, rz = z + rz_new / rz * p, rz_new
    return u, step


def sources(L, gen, smooth_and_point=False):
    """Random sources: white noise (4 sets).  For testing also a smooth set and a single point."""
    f = torch.randn(4, L, L, generator=gen, dtype=torch.float64)
    if not smooth_and_point:
        return f
    k2 = lattice_k2(L)
    smooth = torch.fft.ifft2(torch.fft.fft2(torch.randn(L, L, generator=gen, dtype=torch.float64)) * torch.exp(-k2 * 18)).real
    point = torch.zeros(L, L, dtype=torch.float64)
    point[L // 2, L // 2] = 1.0
    return torch.cat([f, (smooth / smooth.std())[None], point[None]])


def walkers(V, start, n, seed=0):
    """Green's function G(start, y) by following n random walkers (Feynman-Kac).  Returns an L x L array.

    The walker visits y a number of times; it is killed with probability V/(4+V) at every site it stands on.
    G(start, y) = (average number of visits to y) / (4 + V(y))."""
    L = V.shape[0]
    V = V.numpy()
    rng = np.random.default_rng(seed)
    x = np.full(n, start[0])
    y = np.full(n, start[1])
    visits = np.zeros(L * L)
    while len(x):
        visits += np.bincount(x * L + y, minlength=L * L)
        alive = rng.random(len(x)) < 4 / (4 + V[x, y])
        x, y = x[alive], y[alive]
        step = rng.integers(0, 4, len(x))
        x = (x + (step == 0) - (step == 1)) % L
        y = (y + (step == 2) - (step == 3)) % L
    return (visits / n).reshape(L, L) / (4 + V)


def annular_average(a, centre, bins):
    L = a.shape[0]
    ix = np.arange(L)
    dx = (ix[:, None] - centre[0] + L // 2) % L - L // 2
    dy = (ix[None, :] - centre[1] + L // 2) % L - L // 2
    r = np.hypot(dx, dy)
    return np.array([a[(r >= lo) & (r < hi)].mean() for lo, hi in zip(bins[:-1], bins[1:])])


def check():
    """The solver against an independent calculation that uses only random walks."""
    L, xi = 128, 8
    gen = torch.Generator().manual_seed(1)
    V = medium(L, xi, 1.5, gen)
    point = torch.zeros(1, L, L, dtype=torch.float64)
    point[0, L // 2, L // 2] = 1
    start = time.time()
    G, steps = solve(V, point)
    print(f"solver: {steps} conjugate-gradient steps, {time.time() - start:.1f} s, "
          f"residual {(apply(V, G) - point).abs().max():.1e}, V ranges {V.min():.1e} to {V.max():.1e}")
    start = time.time()
    G_walk = walkers(V, (L // 2, L // 2), 400_000)
    print(f"walkers: 400000 walkers, {time.time() - start:.0f} s")
    bins = np.array([0, 1, 2, 3, 5, 8, 12, 16, 24, 32])
    exact, walk = annular_average(G[0].numpy(), (L // 2, L // 2), bins), annular_average(G_walk, (L // 2, L // 2), bins)
    print(" radius     G (solver)    G (walkers)   difference")
    for lo, hi, a, b in zip(bins[:-1], bins[1:], exact, walk):
        print(f" {lo:2d}-{hi:2d}   {a:12.4e}  {b:12.4e}   {100 * (b / a - 1):+6.2f}%")


# data sets: (name, lattice size, fields per screening length, extra test sources)
SETS = [("train", 128, 60, False), ("val", 128, 6, False), ("test128", 128, 12, True),
        ("test256", 256, 10, True), ("test512", 512, 3, True)]


def make(seed=0):
    Path("data").mkdir(exist_ok=True)
    for index, (name, L, per_xi, extra) in enumerate(SETS):
        path = Path(f"data/{name}.npz")
        if path.exists():
            continue
        gen = torch.Generator().manual_seed(seed * 100 + index)
        V, f, u, xis, betas = [], [], [], [], []
        start = time.time()
        for xi in XI:
            for _ in range(per_xi):
                beta = float(1.0 + 1.5 * torch.rand(1, generator=gen))
                v = medium(L, xi, beta, gen)
                s = sources(L, gen, extra)
                solution, steps = solve(v, s)
                V.append(v.float().numpy()); f.append(s.float().numpy()); u.append(solution.float().numpy())
                xis.append(xi); betas.append(beta)
            print(f"{name} (L={L}): xi={xi} done, {len(V)} fields, {(time.time() - start) / 60:.1f} min, last solve {steps} steps", flush=True)
        np.savez(path, V=np.array(V), f=np.array(f), u=np.array(u), xi=np.array(xis), beta=np.array(betas))


if __name__ == "__main__":
    {"check": check, "make": make}[sys.argv[1]]()
