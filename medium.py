"""Gauss's law in a medium: the potential of point charges when the permittivity changes from place to place.

        -div( eps(x) grad phi ) = rho          on an L x L periodic lattice          (units with 4 pi absorbed)

phi lives on the sites.  The flux between two neighbouring sites is c (phi_i - phi_j), where the face conductance c is
the harmonic mean of eps on the two sites, so flux is conserved exactly.  With eps = 1 everywhere this is the plain
lattice Laplacian and phi is the lattice Coulomb potential (-log(r) / 2 pi far from a charge).  For a general eps there
is no formula for the Green's function: that is the whole point.

The medium: ln eps = sigma * g, where g is a Gaussian field with power spectrum k^-beta, smooth below SMALLEST sites
and normalised to mean 0, variance 1.  So the geometric mean of eps is exactly 1 and sigma is the spread of ln eps.
    beta = 0     fluctuations only at the smallest scale: the medium averages out quickly (the negative control)
    beta = 2     equal fluctuation at every scale (scale free)
    beta = 3     dominated by the largest scales
Charges: a periodic box must be neutral, so every set has as many +1 as -1 charges.  phi is fixed to have mean zero.

    python medium.py check [L]                  is the solver right?  five checks with known answers
    python medium.py farfield [L] [media]       is there anything for a far field to learn?  (before any training)
    python medium.py make                       simulate the data sets in data/
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BETAS = [0.0, 1.0, 2.0, 3.0]  # the dial: how much of the medium's structure is at large scales
SIGMAS = [1.0, 2.0]  # spread of ln eps; 2.0 means eps varies by a factor ~50 between -1 and +1 standard deviation
SMALLEST = 1.5  # the medium is smooth below this many sites, so the lattice resolves it
CHARGES = 64  # point charges per set, half +1 and half -1


# -- the lattice ---------------------------------------------------------------------------------------------------
def lattice_k2(L, device=DEVICE):
    """Eigenvalues of the lattice Laplacian (-laplacian e^{ikx} = k2 e^{ikx})."""
    k = 2 * torch.pi * torch.fft.fftfreq(L, dtype=torch.float64, device=device)
    return 4 - 2 * torch.cos(k)[:, None] - 2 * torch.cos(k)[None, :]


def coulomb(rho):
    """phi for eps = 1: the lattice Coulomb potential, by FFT.  The k = 0 mode (net charge, mean of phi) is dropped."""
    k2 = lattice_k2(rho.shape[-1], rho.device)
    gain = torch.where(k2 > 0, 1 / k2, torch.zeros_like(k2))
    return torch.fft.ifft2(torch.fft.fft2(rho) * gain).real


def medium(L, beta, sigma, gen, smallest=SMALLEST):
    """eps(x) = exp(sigma g), g Gaussian with spectrum k^-beta and a smooth cut-off below `smallest` sites."""
    white = torch.randn(L, L, generator=gen, dtype=torch.float64).to(DEVICE)
    k2 = lattice_k2(L)
    amplitude = (k2 + (2 * torch.pi / L) ** 2) ** (-beta / 4) * torch.exp(-k2 * smallest**2 / 4)
    g = torch.fft.ifft2(torch.fft.fft2(white) * amplitude).real
    g = (g - g.mean()) / g.std()
    return torch.exp(sigma * g)


def faces(eps):
    """Conductance of the face between each site and its neighbour in +x (dim -2) and +y (dim -1): harmonic mean."""
    harmonic = lambda a, b: 2 * a * b / (a + b)
    return harmonic(eps, torch.roll(eps, -1, -2)), harmonic(eps, torch.roll(eps, -1, -1))


def apply(c, u):
    """-div(eps grad u).  c = faces(eps).  u: (..., L, L)."""
    cx, cy = c
    jx = cx * (torch.roll(u, -1, -2) - u)  # flux arriving at a site through its +x face
    jy = cy * (torch.roll(u, -1, -1) - u)
    return -(jx - torch.roll(jx, 1, -2)) - (jy - torch.roll(jy, 1, -1))


def solve(eps, rho, tol=1e-10, maxit=20000):
    """phi = (-div eps grad)^-1 rho by conjugate gradients.  rho: (sets, L, L), each set neutral.  phi has mean 0.

    Preconditioner: eps^-1/2 (lattice Laplacian)^-1 eps^-1/2, which is exact for constant eps and close for smooth eps."""
    c = faces(eps)
    s = eps.rsqrt()
    mean0 = lambda a: a - a.mean(dim=(-2, -1), keepdim=True)
    precondition = lambda r: mean0(s * coulomb(s * r))
    inner = lambda a, b: (a * b).sum(dim=(-2, -1), keepdim=True)
    rho = mean0(rho)
    norm = inner(rho, rho).sqrt()
    norm = torch.where(norm > 0, norm, torch.ones_like(norm))  # a set with no charge has phi = 0
    u = precondition(rho)
    r = rho - apply(c, u)
    z = precondition(r)
    p, rz = z.clone(), inner(r, z)
    for step in range(maxit):
        if (inner(r, r).sqrt() / norm).max() < tol:
            break
        Ap = apply(c, p)
        alpha = rz / inner(p, Ap)
        u, r = u + alpha * p, r - alpha * Ap
        z = precondition(r)
        rz_new = inner(r, z)
        p, rz = z + rz_new / rz * p, rz_new
    return mean0(u), step


def charges(L, sets, gen, n=CHARGES):
    """Sets of n point charges on distinct random sites, half +1 and half -1.  Returns (sets, L, L)."""
    rho = torch.zeros(sets, L * L, dtype=torch.float64)
    for k in range(sets):
        where = torch.randperm(L * L, generator=gen)[:n]
        rho[k, where[: n // 2]], rho[k, where[n // 2:]] = 1.0, -1.0
    return rho.reshape(sets, L, L).to(DEVICE)


def point(L, sites):
    """A unit charge on each site, neutralised by a uniform background: the columns of the Green's function."""
    rho = torch.full((len(sites), L, L), -1.0 / L**2, dtype=torch.float64, device=DEVICE)
    for k, (i, j) in enumerate(sites):
        rho[k, i, j] += 1.0
    return rho


def effective(eps, axis):
    """Effective permittivity along `axis` (0 = x, 1 = y): the mean flux when a uniform field E = 1 is applied.

    phi = -x + psi, psi periodic:  -div(eps grad psi) = -div(eps e_x)  ->  solve for psi, then average the flux."""
    c = faces(eps)
    shift = -2 + axis
    rhs = -(c[axis] - torch.roll(c[axis], 1, shift))  # -div(c e_axis)
    psi, _ = solve(eps, rhs[None])
    flux = c[axis] * (1 - (torch.roll(psi[0], -1, shift) - psi[0]))  # c (E - grad psi), E = 1
    return float(flux.mean())


def distance(L, site):
    ix = torch.arange(L, device=DEVICE)
    dx = (ix[:, None] - site[0] + L // 2) % L - L // 2
    dy = (ix[None, :] - site[1] + L // 2) % L - L // 2
    return torch.hypot(dx.double(), dy.double())


# -- checks with known answers -------------------------------------------------------------------------------------
def check(L=128):
    gen = torch.Generator().manual_seed(1)
    rows = []

    def report(name, value, limit, note):
        rows.append((name, value, limit, note))
        print(f"  {'PASS' if value < limit else 'FAIL'}  {name:34s} {value:9.2e}  (limit {limit:.0e})  {note}", flush=True)

    print(f"lattice {L} x {L}, device {DEVICE}")

    # 1. constant eps: the answer is the lattice Coulomb potential divided by eps
    rho = charges(L, 4, gen)
    phi, steps = solve(torch.full((L, L), 3.0, dtype=torch.float64, device=DEVICE), rho)
    exact = coulomb(rho) / 3.0
    report("constant eps = 3", float((phi - exact).norm() / exact.norm()), 1e-8, f"{steps} CG steps")

    # 2. layered eps (changes along x only): series along x, parallel along y, both exact on the lattice
    eps = medium(L, 2.0, 1.5, gen)[:, :1].expand(L, L).contiguous()
    cx, _ = faces(eps)
    series, parallel = float(1 / (1 / cx[:, 0]).mean()), float(eps[:, 0].mean())
    report("layered, across the layers", abs(effective(eps, 0) / series - 1), 1e-8, f"harmonic mean {series:.4f}")
    report("layered, along the layers", abs(effective(eps, 1) / parallel - 1), 1e-8, f"arithmetic mean {parallel:.4f}")

    # 3. reciprocity: G is symmetric, so rho_2 . phi_1 = rho_1 . phi_2
    eps = medium(L, 2.0, 2.0, gen)
    rho = charges(L, 2, gen)
    phi, steps = solve(eps, rho)
    a, b = float((rho[1] * phi[0]).sum()), float((rho[0] * phi[1]).sum())
    report("reciprocity (sigma = 2)", abs(a - b) / abs(a), 1e-8, f"{steps} CG steps, eps from {float(eps.min()):.1e} to {float(eps.max()):.1e}")

    # 4. Gauss's law: the flux out of any box around a charge is its charge, whatever eps does inside
    site = (L // 2, L // 2)
    phi, _ = solve(eps, point(L, [site]))
    phi = phi[0]
    cx, cy = faces(eps)
    worst = 0.0
    for half in (1, 5, 20):
        lo, hi = site[0] - half, site[0] + half  # box of sites lo..hi in both directions
        jx = cx * (phi - torch.roll(phi, -1, 0))  # outward flux through the +x face of each site
        jy = cy * (phi - torch.roll(phi, -1, 1))
        out = (jx[hi, lo:hi + 1].sum() - jx[lo - 1, lo:hi + 1].sum() + jy[lo:hi + 1, hi].sum() - jy[lo:hi + 1, lo - 1].sum())
        enclosed = 1.0 - (2 * half + 1) ** 2 / L**2  # the unit charge minus the background inside the box
        worst = max(worst, abs(float(out) - enclosed))
    report("Gauss's law (boxes of 3, 11, 41)", worst, 1e-8, "flux out = charge in")

    # 5. Matheron: in 2D, isotropic log-normal eps has effective eps = geometric mean = 1.  Holds on average, and only
    #    once the medium averages out inside the box, so use short-range media (beta = 0) and a few of them.
    values = []
    for _ in range(6):
        eps = medium(L, 0.0, 1.0, gen, smallest=3.0)
        values += [effective(eps, 0), effective(eps, 1)]
    values = np.array(values)
    spread = values.std() / np.sqrt(len(values))
    report("Matheron, eps_eff = geometric mean", abs(values.mean() - 1), max(3 * spread, 0.02),
           f"mean {values.mean():.4f} +- {spread:.4f} over {len(values)} (arithmetic mean of eps {np.exp(0.5):.3f})")

    # how hard the solves get
    print("CG steps for a set of charges:")
    for sigma in SIGMAS:
        line = []
        for beta in BETAS:
            _, steps = solve(medium(L, beta, sigma, gen), charges(L, 1, gen))
            line.append(f"beta={beta:.0f}: {steps:4d}")
        print(f"  sigma={sigma:.0f}   " + "   ".join(line))
    return all(value < limit for _, value, limit, _ in rows)


# -- is there anything for a far field to learn? -------------------------------------------------------------------
def farfield(L=128, fields=4, sources=4):
    """Green's-function columns in random media, against the best uniform medium (one scale factor per field).

    What the uniform medium gets wrong is what the network must learn.  A local model with reach R can fix the part of
    the error at distance < R from the charge; the rest needs a far field.  Prints the share of the squared error
    beyond R.  A tree is worth building only if that share is large at beta >= 2 and small at beta = 0."""
    reaches = [3, 6, 12, 24, 48]
    gen = torch.Generator().manual_seed(2)
    print(f"lattice {L} x {L}, {fields} fields x {sources} charges per (beta, sigma)")
    print("share of the uniform-medium error beyond distance R (what a local model of reach R cannot fix)")
    print("  sigma  beta   error of uniform   " + "  ".join(f"R={R:<4d}" for R in reaches))
    for sigma in SIGMAS:
        for beta in BETAS:
            total, beyond, rel = 0.0, np.zeros(len(reaches)), []
            for _ in range(fields):
                eps = medium(L, beta, sigma, gen)
                sites = [tuple(int(v) for v in torch.randint(0, L, (2,), generator=gen)) for _ in range(sources)]
                rho = point(L, sites)
                G, _ = solve(eps, rho)
                G0 = coulomb(rho)
                scale = float((G * G0).sum() / (G0 * G0).sum())  # best uniform eps for this field is 1 / scale
                residual = (G - scale * G0) ** 2
                for k, site in enumerate(sites):
                    r = distance(L, site)
                    total += float(residual[k].sum())
                    beyond += np.array([float(residual[k][r >= R].sum()) for R in reaches])
                rel.append(float((residual.sum() / (G**2).sum()).sqrt()))
            print(f"  {sigma:5.1f}  {beta:4.1f}   {100 * np.mean(rel):8.2f}%          "
                  + "  ".join(f"{100 * b / total:5.1f}%" for b in beyond), flush=True)


# -- data sets ------------------------------------------------------------------------------------------------------
# (name, lattice size, media per (beta, sigma), charge sets per medium, add Green's-function columns)
SETS = [("train", 128, 60, 4, False), ("val", 128, 6, 4, False), ("test128", 128, 12, 4, True),
        ("test256", 256, 8, 4, True), ("test512", 512, 3, 4, True)]
COLUMNS = 2  # Green's-function columns per test medium, for looking at G itself


def make(seed=0):
    Path("data").mkdir(exist_ok=True)
    for index, (name, L, per, sets, columns) in enumerate(SETS):
        path = Path(f"data/{name}.npz")
        if path.exists():
            print(f"{path} exists, skipped")
            continue
        gen = torch.Generator().manual_seed(seed * 100 + index)
        eps_all, rho_all, phi_all, betas, sigmas = [], [], [], [], []
        start = time.time()
        for sigma in SIGMAS:
            for beta in BETAS:
                for _ in range(per):
                    eps = medium(L, beta, sigma, gen)
                    rho = charges(L, sets, gen)
                    if columns:
                        sites = [tuple(int(v) for v in torch.randint(0, L, (2,), generator=gen)) for _ in range(COLUMNS)]
                        rho = torch.cat([rho, point(L, sites)])
                    phi, steps = solve(eps, rho)
                    eps_all.append(eps.float().cpu().numpy())
                    rho_all.append(rho.float().cpu().numpy())
                    phi_all.append(phi.float().cpu().numpy())
                    betas.append(beta)
                    sigmas.append(sigma)
                print(f"{name} (L={L}): sigma={sigma} beta={beta} done, {len(eps_all)} media, "
                      f"{(time.time() - start) / 60:.1f} min, last solve {steps} CG steps", flush=True)
        np.savez(path, eps=np.array(eps_all), rho=np.array(rho_all), phi=np.array(phi_all),
                 beta=np.array(betas), sigma=np.array(sigmas), columns=COLUMNS if columns else 0)


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "check"
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    many = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    {"check": lambda: check(size), "farfield": lambda: farfield(size, fields=many), "make": make}[task]()
