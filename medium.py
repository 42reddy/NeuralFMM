"""Hydrodynamic interactions in a suspension: the slow flow of a viscous fluid full of nearly rigid particles.

        -div( 2 mu(x) e(u) ) + grad p = f,     div u = 0,     e(u) = (grad u + grad u^T) / 2

on an L x L periodic lattice.  mu = 1 in the fluid and MU_P inside the particles (discs).  A particle much more viscous
than the fluid moves as a rigid body, and nothing holds it in place, so it is force-free and torque-free: it does not
absorb momentum, only redirects it.  The far field of a point force is therefore still the free-space Stokeslet
(the Oseen tensor), just with an effective viscosity: no screening.  With no particles the Green's function is the
lattice Oseen tensor (one FFT); with particles there is no formula: that is the whole point.

The lattice: a MAC (staggered) grid.  u_x sits on the x-face of each site (i + 1/2, j), u_y on the y-face (i, j + 1/2),
and forces sit where the velocities do.  The flow comes from a stream function psi on the cell corners,
    u_x = psi[i, j] - psi[i, j - 1],     u_y = -(psi[i, j] - psi[i - 1, j]),
so div u = 0 exactly.  psi minimises the dissipation  sum mu e:e  minus the work  sum f.u, which gives an SPD system
    A psi = C^T f,     A = (curl)^T (strain)^T 4 mu (strain) (curl),
solved by conjugate gradients.  For mu = 1, A is the square of the lattice Laplacian.  The Green's function
G = C A^-1 C^T is symmetric: the Lorentz reciprocal theorem.

The medium: discs of radius R placed at random (random sequential adsorption), at least one fluid site apart, filling a
fraction phi of the box.  Two dials:
    R      size of the particles (3 / 5 / 9 sites, against the local model's reach of 12)
    phi    how crowded (0.1 = dilute, 0.25 = crowded): many-body hydrodynamics
The length scale is the particle size, fixed in sites, so a 512 box is a bigger sample of the same suspension.
Forces: point forces of unit size and random direction on random sites (in the fluid or inside particles).

    python medium.py check [L]                  is the solver right?  checks with known answers
    python medium.py farfield [L] [media]       is there anything for a far field to learn?  (before any training)
    python medium.py make [names]               simulate the data sets in data/stokes/ (all, or only those named)
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MU_P = 1000.0  # viscosity of the particles: rigid to 0.1%
RADII = [3, 5, 9]  # particle radius in sites
FRACTIONS = [0.1, 0.25]  # area fraction of particles
FORCES = 64  # point forces per set
DATA = Path("data/stokes")  # kept apart from the data of earlier systems


# -- the lattice ---------------------------------------------------------------------------------------------------
def lattice_k2(L, device=DEVICE):
    """Eigenvalues of the lattice Laplacian (-laplacian e^{ikx} = k2 e^{ikx})."""
    k = 2 * torch.pi * torch.fft.fftfreq(L, dtype=torch.float64, device=device)
    return 4 - 2 * torch.cos(k)[:, None] - 2 * torch.cos(k)[None, :]


def velocity(psi):
    """(..., L, L) stream function on the corners -> (..., 2, L, L) velocity on the faces.  div u = 0 exactly."""
    return torch.stack([psi - torch.roll(psi, 1, -1), -(psi - torch.roll(psi, 1, -2))], -3)


def curl_t(f):
    """The adjoint of `velocity`: (..., 2, L, L) forces on the faces -> (..., L, L) on the corners.  Gradients
    (pressure) and uniform forces give zero."""
    fx, fy = f[..., 0, :, :], f[..., 1, :, :]
    return (fx - torch.roll(fx, -1, -1)) - (fy - torch.roll(fy, -1, -2))


def biharmonic_inverse(r):
    """(lattice Laplacian)^-2 by FFT, k = 0 dropped."""
    k2 = lattice_k2(r.shape[-1], r.device)
    gain = torch.where(k2 > 0, 1 / k2**2, torch.zeros_like(k2))
    return torch.fft.ifft2(torch.fft.fft2(r) * gain).real


def oseen(f):
    """u for mu = 1 everywhere: the lattice Oseen tensor applied to f, by FFT.  f: (..., 2, L, L)."""
    return velocity(biharmonic_inverse(curl_t(f)))


def corners(mu):
    """Viscosity on the cell corners (where the shear rate lives): geometric mean of the four cells around."""
    log = mu.log()
    return torch.exp((log + torch.roll(log, -1, -2) + torch.roll(log, -1, -1) + torch.roll(log, (-1, -1), (-2, -1))) / 4)


def apply(mu, mu_n, psi):
    """A psi: the gradient of the dissipation sum 2 mu (e_xx^2 + e_xy^2) over psi.  mu on cells, mu_n on corners."""
    u, v = psi - torch.roll(psi, 1, -1), -(psi - torch.roll(psi, 1, -2))
    exx = u - torch.roll(u, 1, -2)  # on the cells (e_yy = -e_xx)
    exy = 0.5 * ((torch.roll(u, -1, -1) - u) + (torch.roll(v, -1, -2) - v))  # on the corners
    a, b = 4 * mu * exx, 4 * mu_n * exy
    gu = (a - torch.roll(a, -1, -2)) + 0.5 * (torch.roll(b, 1, -1) - b)
    gv = 0.5 * (torch.roll(b, 1, -2) - b)
    return (gu - torch.roll(gu, -1, -1)) - (gv - torch.roll(gv, -1, -2))


def solve(mu, f, tol=1e-9, maxit=50000):
    """u = G f by conjugate gradients on the stream function.  mu: (L, L).  f: (sets, 2, L, L).  Returns (u, steps).

    Preconditioner: the fluid's own operator, (biharmonic)^-1 / mu_min.  The particles only stiffen the system, so the
    spectrum lies in [1, MU_P] and CG needs ~ sqrt(MU_P) log(1 / tol) steps (about 250 for MU_P = 1000), whatever L.
    (Scaling by mu^-1/2, which works for -div(eps grad), does not converge here.)"""
    mu_n = corners(mu)
    lowest = mu.min()
    mean0 = lambda a: a - a.mean(dim=(-2, -1), keepdim=True)
    precondition = lambda r: mean0(biharmonic_inverse(r)) / lowest
    inner = lambda a, b: (a * b).sum(dim=(-2, -1), keepdim=True)
    rhs = curl_t(f)
    norm = inner(rhs, rhs).sqrt()
    norm = torch.where(norm > 0, norm, torch.ones_like(norm))
    psi = precondition(rhs)
    r = rhs - apply(mu, mu_n, psi)
    z = precondition(r)
    p, rz = z.clone(), inner(r, z)
    for step in range(maxit):
        if (inner(r, r).sqrt() / norm).max() < tol:
            break
        Ap = apply(mu, mu_n, p)
        alpha = rz / inner(p, Ap)
        psi, r = psi + alpha * p, r - alpha * Ap
        z = precondition(r)
        rz_new = inner(r, z)
        p, rz = z + rz_new / rz * p, rz_new
    return velocity(psi), step


# -- the suspension ------------------------------------------------------------------------------------------------
def particles(L, radius, fraction, gen):
    """mu (L, L): discs of `radius` on integer centres, placed in random order wherever they fit (centres at least
    2 radius + 2 apart, so one fluid site separates any two discs), until the discs cover `fraction` of the box."""
    rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,), generator=gen)))
    r = int(math.ceil(radius))
    dx, dy = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1), indexing="ij")
    disc = dx**2 + dy**2 <= radius**2
    gap = 2 * radius + 2
    g = int(math.ceil(gap))
    ex, ey = np.meshgrid(np.arange(-g, g + 1), np.arange(-g, g + 1), indexing="ij")
    keep_out = ex**2 + ey**2 < gap**2
    blocked = np.zeros((L, L), bool)
    inside = np.zeros((L, L), bool)
    for site in rng.permutation(L * L):
        i, j = divmod(int(site), L)
        if blocked[i, j]:
            continue
        inside[np.ix_((i + np.arange(-r, r + 1)) % L, (j + np.arange(-r, r + 1)) % L)] |= disc
        blocked[np.ix_((i + np.arange(-g, g + 1)) % L, (j + np.arange(-g, g + 1)) % L)] |= keep_out
        if inside.mean() >= fraction:
            break
    mu = np.where(inside, MU_P, 1.0)
    return torch.tensor(mu, dtype=torch.float64, device=DEVICE)


def forces(L, sets, gen, n=FORCES):
    """Sets of n point forces of unit size and random direction on distinct random sites.  Returns (sets, 2, L, L)."""
    f = torch.zeros(sets, 2, L * L, dtype=torch.float64)
    for k in range(sets):
        where = torch.randperm(L * L, generator=gen)[:n]
        angle = 2 * math.pi * torch.rand(n, generator=gen, dtype=torch.float64)
        f[k, 0, where], f[k, 1, where] = torch.cos(angle), torch.sin(angle)
    return f.reshape(sets, 2, L, L).to(DEVICE)


def point(L, sites, components):
    """A unit force on one face per set: the columns of the Green's function."""
    f = torch.zeros(len(sites), 2, L, L, dtype=torch.float64, device=DEVICE)
    for k, ((i, j), c) in enumerate(zip(sites, components)):
        f[k, c, i, j] = 1.0
    return f


def transform(mu, vec, swap=False, flip_x=False, flip_y=False):
    """A symmetry of the square lattice applied to a medium (..., L, L) and a staggered vector field (..., 2, L, L).
    Swap exchanges x and y; flips mirror an axis.  A face at i + 1/2 lands on -i - 1/2, a site at i on -i."""
    site = lambda a, d: torch.roll(torch.flip(a, (d,)), 1, d)
    if swap:
        mu, vec = mu.transpose(-2, -1), torch.flip(vec, (-3,)).transpose(-2, -1)
    if flip_x:
        mu = site(mu, -2)
        vec = torch.stack([-torch.flip(vec[..., 0, :, :], (-2,)), site(vec[..., 1, :, :], -2)], -3)
    if flip_y:
        mu = site(mu, -1)
        vec = torch.stack([site(vec[..., 0, :, :], -1), -torch.flip(vec[..., 1, :, :], (-1,))], -3)
    return mu, vec


def effective(mu, axis):
    """Effective viscosity from the longest wave: a shear force along x varying in y (axis 0), or along y varying in
    x (axis 1).  In a uniform fluid u = f / (mu k2) exactly, so mu_eff = <f, f> / (k2 <u, f>).  The sine and the
    cosine wave together shear every place equally, so the answer does not depend on where the particles sit."""
    L = mu.shape[-1]
    phase = 2 * torch.pi * torch.arange(L, dtype=torch.float64, device=DEVICE) / L
    f = torch.zeros(2, 2, L, L, dtype=torch.float64, device=DEVICE)
    for k, wave in enumerate((torch.sin(phase), torch.cos(phase))):
        f[k, axis] = wave[None, :] if axis == 0 else wave[:, None]
    u, _ = solve(mu, f)
    k2 = 2 - 2 * math.cos(2 * math.pi / L)
    return float((f * f).sum() / (k2 * (u * f).sum()))


def distance(L, site):
    ix = torch.arange(L, device=DEVICE)
    dx = (ix[:, None] - site[0] + L // 2) % L - L // 2
    dy = (ix[None, :] - site[1] + L // 2) % L - L // 2
    return torch.hypot(dx.double(), dy.double())


# -- checks with known answers -------------------------------------------------------------------------------------
def check(L=64):
    gen = torch.Generator().manual_seed(1)
    rows = []

    def report(name, value, limit, note):
        rows.append((name, value, limit, note))
        print(f"  {'PASS' if value < limit else 'FAIL'}  {name:36s} {value:9.2e}  (limit {limit:.0e})  {note}", flush=True)

    print(f"lattice {L} x {L}, device {DEVICE}, particle viscosity {MU_P:g}")

    # 1. uniform fluid: the answer is the lattice Oseen tensor divided by mu
    f = forces(L, 3, gen)
    u, steps = solve(torch.full((L, L), 3.0, dtype=torch.float64, device=DEVICE), f)
    exact = oseen(f) / 3.0
    report("uniform mu = 3: Oseen / mu", float((u - exact).norm() / exact.norm()), 1e-8, f"{steps} CG steps")

    # 2. the stream-function operator for mu = 1 is the squared Laplacian (checks apply() against the FFT)
    psi = torch.randn(L, L, dtype=torch.float64, device=DEVICE)
    psi = psi - psi.mean()
    one = torch.ones(L, L, dtype=torch.float64, device=DEVICE)
    lap2 = torch.fft.ifft2(torch.fft.fft2(psi) * lattice_k2(L) ** 2).real
    report("dissipation operator = Laplacian^2", float((apply(one, one, psi) - lap2).norm() / lap2.norm()), 1e-12, "mu = 1")

    # 3. reciprocity: f_2 . u_1 = f_1 . u_2
    mu = particles(L, 5, 0.25, gen)
    f = forces(L, 2, gen)
    u, steps = solve(mu, f)
    a, b = float((f[1] * u[0]).sum()), float((f[0] * u[1]).sum())
    report("reciprocity (Lorentz)", abs(a - b) / abs(a), 1e-7, f"{steps} CG steps, {100 * float((mu > 1).double().mean()):.0f}% particles")

    # 4. the lattice symmetries used for data augmentation: transform, solve = solve, transform
    worst = 0.0
    for swap, fx, fy in [(True, False, False), (False, True, False), (False, False, True), (True, True, True)]:
        mu_t, f_t = transform(mu, f[:1], swap, fx, fy)
        u_t, _ = solve(mu_t, f_t)
        worst = max(worst, float((u_t - transform(mu, u[:1], swap, fx, fy)[1]).norm() / u_t.norm()))
    report("lattice symmetries (augmentation)", worst, 1e-7, "swap x/y, mirror x, mirror y")

    # 5. incompressible everywhere, rigid inside the particles
    ux, uy = u[0, 0], u[0, 1]
    div = (ux - torch.roll(ux, 1, 0)) + (uy - torch.roll(uy, 1, 1))
    report("div u = 0", float(div.abs().max() / u.abs().max()), 1e-12, "built in")
    exx = (ux - torch.roll(ux, 1, 0)).abs()
    inside = (mu > 1) & (torch.roll(mu, 1, 0) > 1) & (torch.roll(mu, -1, 0) > 1)
    ratio = float(exx[inside].mean() / exx[mu == 1].mean())
    report("rigid particles: strain in / out", ratio, 10 / MU_P, "a rigid body does not deform")

    # 6. Einstein: a dilute suspension of rigid discs has mu_eff = 1 + 2 phi (2D; Brady 1983).  Needs discs large
    #    against a site: small pixelated discs act about half a site bigger than their pixel area (R = 3 gives ~3,
    #    R = 10 ~2.27, R = 20 ~2.17: radius R + 1/2 predicts 2.20 and 2.10), which changes nothing for learning.
    #    So: R = 20, phi ~ 0.02, on a 256 lattice.
    values, phis = [], []
    for _ in range(1):
        mu = particles(256, 20, 0.015, gen)
        phis.append(float((mu > 1).double().mean()))
        values += [effective(mu, 0), effective(mu, 1)]
    intrinsic = (np.mean(values) - 1) / np.mean(phis)
    report("Einstein: (mu_eff - 1) / phi = 2", abs(intrinsic / 2 - 1), 0.1,
           f"measured {intrinsic:.2f} at phi = {np.mean(phis):.3f} (mu_eff {np.mean(values):.4f})")

    print("CG steps for a set of forces:")
    for fraction in FRACTIONS:
        line = []
        for radius in RADII:
            _, steps = solve(particles(L, radius, fraction, gen), forces(L, 1, gen))
            line.append(f"R={radius}: {steps:5d}")
        print(f"  phi={fraction:.2f}   " + "   ".join(line))
    return all(value < limit for _, value, limit, _ in rows)


# -- is there anything for a far field to learn? -------------------------------------------------------------------
def farfield(L=128, fields=4, sources=4):
    """Green's-function columns in random suspensions, against the best uniform fluid (one viscosity per field).

    What the uniform fluid gets wrong is what the network must learn.  A local model with reach R can fix the part of
    the error at distance < R from the force; the rest needs a far field.  Prints the share of the squared error
    beyond R.  A tree is worth building only if that share is large for big or crowded particles."""
    reaches = [3, 6, 12, 24, 48]
    gen = torch.Generator().manual_seed(2)
    print(f"lattice {L} x {L}, {fields} suspensions x {sources} point forces per (R, phi)")
    print("share of the uniform-fluid error beyond distance R (what a local model of reach R cannot fix)")
    print("    phi   R   error of uniform   " + "  ".join(f"R={R:<4d}" for R in reaches))
    for fraction in FRACTIONS:
        for radius in RADII:
            total, beyond, rel = 0.0, np.zeros(len(reaches)), []
            for _ in range(fields):
                mu = particles(L, radius, fraction, gen)
                sites = [tuple(int(v) for v in torch.randint(0, L, (2,), generator=gen)) for _ in range(sources)]
                f = point(L, sites, [k % 2 for k in range(sources)])
                G, _ = solve(mu, f)
                G0 = oseen(f)
                scale = float((G * G0).sum() / (G0 * G0).sum())
                residual = ((G - scale * G0) ** 2).sum(1)
                for k, site in enumerate(sites):
                    r = distance(L, site)
                    total += float(residual[k].sum())
                    beyond += np.array([float(residual[k][r >= R].sum()) for R in reaches])
                rel.append(float((residual.sum() / (G**2).sum()).sqrt()))
            print(f"   {fraction:4.2f}  {radius:2d}   {100 * np.mean(rel):8.2f}%          "
                  + "  ".join(f"{100 * b / total:5.1f}%" for b in beyond), flush=True)


# -- data sets ------------------------------------------------------------------------------------------------------
# (name, lattice size, suspensions per (R, phi), force sets per suspension, add Green's-function columns)
SETS = [("train", 128, 60, 4, False), ("train256", 256, 10, 4, False), ("val", 128, 6, 4, False),
        ("test128", 128, 12, 4, True), ("test256", 256, 8, 4, True), ("test512", 512, 3, 4, True)]
COLUMNS = 2  # Green's-function columns per test suspension (one x force, one y force)


def make(seed=0, only=None):
    DATA.mkdir(parents=True, exist_ok=True)
    for index, (name, L, per, sets, columns) in enumerate(SETS):
        path = DATA / f"{name}.npz"
        if path.exists() or (only and name not in only):
            print(f"{path} exists or not asked for, skipped")
            continue
        gen = torch.Generator().manual_seed(seed * 100 + index)
        mu_all, f_all, u_all, radii, fractions = [], [], [], [], []
        start = time.time()
        for fraction in FRACTIONS:
            for radius in RADII:
                for _ in range(per):
                    mu = particles(L, radius, fraction, gen)
                    f = forces(L, sets, gen)
                    if columns:
                        sites = [tuple(int(v) for v in torch.randint(0, L, (2,), generator=gen)) for _ in range(COLUMNS)]
                        f = torch.cat([f, point(L, sites, list(range(COLUMNS)))])
                    u, steps = solve(mu, f)
                    mu_all.append(mu.float().cpu().numpy())
                    f_all.append(f.float().cpu().numpy())
                    u_all.append(u.float().cpu().numpy())
                    radii.append(radius)
                    fractions.append(fraction)
                print(f"{name} (L={L}): phi={fraction} R={radius} done, {len(mu_all)} suspensions, "
                      f"{(time.time() - start) / 60:.1f} min, last solve {steps} CG steps", flush=True)
        np.savez_compressed(path, mu=np.array(mu_all), force=np.array(f_all), velocity=np.array(u_all),
                            radius=np.array(radii), fraction=np.array(fractions), columns=COLUMNS if columns else 0)


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "check"
    if task == "make":
        make(only=sys.argv[2:] or None)
    else:
        size = int(sys.argv[2]) if len(sys.argv) > 2 else 64
        many = int(sys.argv[3]) if len(sys.argv) > 3 else 4
        {"check": lambda: check(size), "farfield": lambda: farfield(size, fields=many)}[task]()
