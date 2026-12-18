"""Poisson equation around a molecule made of spheres, by finite differences.

    -div(eps grad phi) = 4 pi rho

Lengths in angstrom, charges in units of e, so phi is in e/angstrom; multiply an
energy by COULOMB to get kcal/mol. The molecule is the union of the spheres
(centres, radii): eps = eps_in inside and eps_out outside.

The reaction potential is phi(solvated) - phi(uniform eps_in), both solved on the
same grid, so that the singular self potential of each point charge cancels.
"""
import numpy as np
from scipy.fft import dstn, idstn, next_fast_len
from scipy.spatial import cKDTree

COULOMB = 332.0637  # e^2 / angstrom in kcal/mol
FFT_THREADS = -1  # set to 1 when many solves run side by side


class Grid:
    """Cube of n^3 interior nodes with spacing h, plus one boundary layer."""

    def __init__(self, centres, radii, h, pad):
        lo = (centres - radii[:, None]).min(axis=0) - pad
        hi = (centres + radii[:, None]).max(axis=0) + pad
        # n + 1 cells; chosen so that the sine transform is fast
        self.n = next_fast_len(int(np.ceil((hi - lo).max() / h)), real=True) - 1
        self.h = h
        # nodes lie on the fixed lattice h * integers, wherever the molecule is
        self.origin = h * np.round(((lo + hi) / 2 - h * (self.n + 1) / 2) / h)
        self.axes = [self.origin[d] + h * np.arange(self.n + 2) for d in range(3)]


def surface_distance(grid, centres, radii):
    """min over atoms of (distance to centre - radius): negative inside.

    Only exact within two spacings of the surface, which is all that is used.
    """
    h = grid.h
    f = np.full((grid.n + 2,) * 3, 2 * h)
    for c, a in zip(centres, radii):
        lo = np.maximum(np.floor((c - a - 2 * h - grid.origin) / h).astype(int), 0)
        hi = np.minimum(np.ceil((c + a + 2 * h - grid.origin) / h).astype(int) + 1, grid.n + 2)
        box = tuple(slice(l, u) for l, u in zip(lo, hi))
        x, y, z = np.ix_(*[grid.axes[d][box[d]] - c[d] for d in range(3)])
        f[box] = np.minimum(f[box], np.sqrt(x**2 + y**2 + z**2) - a)
    return f


def excluded_surface_distance(grid, centres, radii, probe=1.4, spacing=0.25):
    """Like surface_distance, for the solvent-excluded (molecular) surface.

    Inside is everything a probe sphere cannot reach: the points farther than
    `probe` from every allowed position of the probe's centre. Those positions
    are bounded by the spheres of radius a + probe, sampled here by points.
    """
    outer = radii + probe
    tree = cKDTree(centres)
    points = []
    for c, a in zip(centres, outer):
        n = int(4 * np.pi * a**2 / spacing**2)
        k = np.arange(n) + 0.5
        z = 1 - 2 * k / n
        angle = np.pi * (1 + 5**0.5) * k
        ring = np.sqrt(1 - z**2)
        p = c + a * np.stack([ring * np.cos(angle), ring * np.sin(angle), z], axis=1)
        for j in tree.query_ball_point(c, a + outer.max()):
            if 0 < np.linalg.norm(centres[j] - c) < a + outer[j]:
                p = p[((p - centres[j]) ** 2).sum(axis=1) >= outer[j] ** 2]
        points.append(p)
    accessible = cKDTree(np.concatenate(points))

    vdw = surface_distance(grid, centres, radii)
    f = np.where(surface_distance(grid, centres, outer) < 0, -2 * grid.h, probe)
    near = np.nonzero((f < 0) & (vdw > -2 * grid.h))  # deeper nodes are surely inside
    nodes = np.stack([grid.axes[d][near[d]] for d in range(3)], axis=1)
    f[near] = probe - accessible.query(nodes)[0]
    return f


def face_permittivity(f, eps_in, eps_out):
    """eps on the three sets of cell faces.

    Where the surface cuts the line joining two nodes, the two materials are in
    series: 1/eps = t/eps_in + (1 - t)/eps_out, t being the fraction inside.
    """
    faces = []
    for d in range(3):
        f0 = np.moveaxis(f, d, 0)[:-1]
        f1 = np.moveaxis(f, d, 0)[1:]
        inside = (f0 < 0).astype(float)
        inside = np.where((f1 < 0) == (f0 < 0), inside, 0.0)
        cut = (f0 < 0) != (f1 < 0)
        t = np.abs(np.minimum(f0[cut], f1[cut])) / np.abs(f0[cut] - f1[cut])
        inside[cut] = t
        eps = 1.0 / (inside / eps_in + (1 - inside) / eps_out)
        eps = np.moveaxis(eps, 0, d)
        # keep interior nodes in the two other directions
        index = [slice(1, -1)] * 3
        index[d] = slice(None)
        faces.append(eps[tuple(index)])
    return faces


# ---- charges <-> grid -----------------------------------------------------

def trilinear(grid, positions):
    """Interior-node indices and weights, shape (N, 8), of each position."""
    s = (positions - grid.origin) / grid.h - 1  # in units of interior nodes
    i0 = np.floor(s).astype(int)
    t = s - i0
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    index = i0[:, None, :] + corners[None, :, :]
    weight = np.prod(np.where(corners[None] == 1, t[:, None, :], 1 - t[:, None, :]), axis=2)
    flat = np.ravel_multi_index(tuple(np.moveaxis(index, 2, 0)), (grid.n,) * 3)
    return flat, weight


def boundary_values(grid, positions, q, eps):
    """Coulomb potential sum q / (eps r) on the six faces of the cube."""
    inner = [a[1:-1] for a in grid.axes]
    values = []
    for d in range(3):
        for end in (0, -1):
            coords = list(inner)
            coords[d] = grid.axes[d][[end]]
            x, y, z = np.ix_(*coords)
            phi = 0.0
            for p, qi in zip(positions, q):
                phi = phi + qi / np.sqrt((x - p[0])**2 + (y - p[1])**2 + (z - p[2])**2)
            values.append((d, end, np.squeeze(phi, axis=d) / eps))
    return values


def right_hand_side(grid, positions, q, faces, eps_boundary):
    flat, w = trilinear(grid, positions)
    b = np.bincount(flat.ravel(), weights=(w * q[:, None]).ravel(), minlength=grid.n**3)
    b = b.reshape((grid.n,) * 3) * (4 * np.pi / grid.h)
    for d, end, phi in boundary_values(grid, positions, q, eps_boundary):
        layer = [slice(None)] * 3
        layer[d] = end
        b[tuple(layer)] += faces[d][tuple(layer)] * phi
    return b


# ---- linear solver --------------------------------------------------------

def apply_operator(phi, faces):
    """sum over faces of eps * (phi_here - phi_neighbour), boundary values zero."""
    out = np.zeros_like(phi)
    for d in range(3):
        p = np.moveaxis(phi, d, 0)
        o = np.moveaxis(out, d, 0)
        e = np.moveaxis(faces[d], d, 0)
        flux = e[1:-1] * (p[1:] - p[:-1])
        o[:-1] -= flux
        o[1:] += flux
        o[0] += e[0] * p[0]
        o[-1] += e[-1] * p[-1]
    return out


def solve_uniform(b):
    """Exact solution of the constant eps = 1 problem by sine transforms."""
    n = b.shape[0]
    lam = 2 - 2 * np.cos(np.pi * np.arange(1, n + 1) / (n + 1))
    bk = dstn(b, type=1, workers=FFT_THREADS)
    bk /= lam[:, None, None] + lam[None, :, None] + lam[None, None, :]
    return idstn(bk, type=1, workers=FFT_THREADS)


def conjugate_gradient(faces, b, rtol=1e-7, max_steps=500):
    """Preconditioned by the constant-eps solver, scaled by the local eps."""
    node_eps = 0.0
    for d in range(3):
        e = np.moveaxis(faces[d], d, 0)
        node_eps = node_eps + np.moveaxis(e[1:] + e[:-1], 0, d)
    s = 1 / np.sqrt(node_eps / 6)

    def precondition(r):
        return s * solve_uniform(s * r)

    x = np.zeros_like(b)
    r = b.copy()
    z = precondition(r)
    p = z.copy()
    rz = np.vdot(r, z)
    target = rtol * np.linalg.norm(b)
    for step in range(1, max_steps + 1):
        Ap = apply_operator(p, faces)
        alpha = rz / np.vdot(p, Ap)
        x += alpha * p
        r -= alpha * Ap
        if np.linalg.norm(r) < target:
            return x, step
        z = precondition(r)
        rz, rz_old = np.vdot(r, z), rz
        p = z + (rz / rz_old) * p
    raise RuntimeError("conjugate gradients did not converge")


# ---- reaction field -------------------------------------------------------

def reaction_potential(centres, radii, positions, q, eps_in=2.0, eps_out=80.0, h=0.5, pad=8.0,
                       return_info=False):
    """Reaction potential at `positions` due to the charges `q` placed there."""
    grid = Grid(centres, radii, h, pad)
    faces = face_permittivity(surface_distance(grid, centres, radii), eps_in, eps_out)
    phi, steps = conjugate_gradient(faces, right_hand_side(grid, positions, q, faces, eps_out))

    uniform = [np.full(f.shape, float(eps_in)) for f in faces]
    phi_uniform = solve_uniform(right_hand_side(grid, positions, q, uniform, eps_in)) / eps_in

    flat, w = trilinear(grid, positions)
    phi_reaction = ((phi - phi_uniform).ravel()[flat] * w).sum(axis=1)
    if return_info:
        return phi_reaction, {"nodes": grid.n, "cg_steps": steps}
    return phi_reaction


class Molecule:
    """A molecule placed on the grid once, to be solved for many charge sets."""

    def __init__(self, centres, radii, eps_in=1.0, eps_out=80.0, h=0.5, pad=6.0, probe=1.4):
        self.eps_in, self.eps_out = eps_in, eps_out
        self.positions = centres
        self.grid = Grid(centres, radii, h, pad)
        f = excluded_surface_distance(self.grid, centres, radii, probe)
        self.faces = face_permittivity(f, eps_in, eps_out)
        self.flat, self.w = trilinear(self.grid, centres)

    def reaction_potential(self, q, rtol=1e-4):
        """At the atom centres, due to charges q on the atom centres.

        In single precision: twice as fast, and it differs from double precision
        by about 2e-5, far below the grid error.
        """
        faces = [f.astype(np.float32) for f in self.faces]
        b = right_hand_side(self.grid, self.positions, q, faces, self.eps_out).astype(np.float32)
        phi, _ = conjugate_gradient(faces, b, rtol=rtol)
        uniform = [np.broadcast_to(float(self.eps_in), f.shape) for f in faces]
        b = right_hand_side(self.grid, self.positions, q, uniform, self.eps_in).astype(np.float32)
        phi -= solve_uniform(b) / self.eps_in
        return (phi.ravel()[self.flat] * self.w).sum(axis=1)


def solvation_energy(q, phi_reaction):
    """In kcal/mol."""
    return 0.5 * COULOMB * np.dot(q, phi_reaction)


# ---- exact answers --------------------------------------------------------

def born_energy(q, a, eps_in=2.0, eps_out=80.0):
    """Charge at the centre of a sphere of radius a, kcal/mol."""
    return 0.5 * COULOMB * q**2 / a * (1 / eps_out - 1 / eps_in)


def kirkwood_matrix(positions, a, eps_in=2.0, eps_out=80.0, l_max=400):
    """R[i, j] for charges inside a sphere of radius a centred on the origin.

    The reaction potential is R @ q (Kirkwood 1934).
    """
    r = np.linalg.norm(positions, axis=1)
    unit = positions / np.where(r > 0, r, 1)[:, None]
    cos = np.clip(unit @ unit.T, -1, 1)
    ratio = np.outer(r, r) / a**2
    R = np.zeros_like(cos)
    p_previous, p = np.zeros_like(cos), np.ones_like(cos)  # Legendre P_{l-1}, P_l
    power = np.ones_like(cos)
    for l in range(l_max + 1):
        coefficient = (eps_in - eps_out) * (l + 1) / (eps_in * (eps_in * l + eps_out * (l + 1)))
        R += coefficient / a * power * p
        p_previous, p = p, ((2 * l + 1) * cos * p - l * p_previous) / (l + 1)
        power = power * ratio
    return R
