"""Generalized Born: the standard formula for the water's response, as used in molecular dynamics.

    phi_i = -k (1 - 1/80) sum_j q_j / sqrt(r_ij^2 + B_i B_j exp(-r_ij^2 / (4 B_i B_j)))          Still et al. (1990)

The sum includes j = i.  B_i, the Born radius, says how deeply atom i is buried.  Two recipes for it:

    HCT    Hawkins, Cramer, Truhlar (1996); AMBER igb = 1
    OBC    Onufriev, Bashford, Case (2004), their second model; AMBER igb = 5

Nothing is fitted here, and the cost is N^2.

Run `python gb.py` for the self-test.
"""

import torch

from data import COULOMB

K = COULOMB * (1 - 1 / 80)
SCREEN = {1: 0.85, 6: 0.72, 7: 0.79, 8: 0.85, 15: 0.86, 16: 0.96}  # by atomic number
OFFSET = 0.09  # A, taken off the atomic radii
LARGEST = 30.0  # A; HCT can give infinite or negative radii for deeply buried atoms
RECIPES = ("HCT", "OBC")


def descreening(pos, rho, s, rows):
    """For atoms `rows`: 1/(4 pi) times the integral of 1/d^4 over the (shrunken) spheres of all other atoms, outside the
    atom itself.  Atom j has radius s_j, atom i has radius rho_i."""
    d = torch.cdist(pos[rows], pos)
    own = torch.zeros_like(d, dtype=torch.bool)
    own[torch.arange(len(rows)), rows] = True
    d = torch.where(own, 1.0, d)
    R = rho[rows][:, None]
    lower, upper = torch.maximum(R, (d - s).abs()), d + s
    part = 0.5 * (1 / lower - 1 / upper - torch.log(upper / lower) / (2 * d)
                  + (d ** 2 - s ** 2) / (4 * d) * (1 / upper ** 2 - 1 / lower ** 2))
    part = part + torch.where(s - d > R, 1 / R - 1 / lower, 0.0)  # atom i lies entirely inside atom j
    return torch.where(own | (R >= upper), 0.0, part).sum(1)


def born_radii(pos, z, radius, recipe, rows=2000):
    table = torch.zeros(20, dtype=pos.dtype, device=pos.device)
    for number, value in SCREEN.items():
        table[number] = value
    rho = radius - OFFSET
    integral = torch.cat([descreening(pos, rho, rho * table[z], r) for r in torch.arange(len(pos), device=pos.device).split(rows)])
    if recipe == "HCT":
        inverse = 1 / rho - integral
    else:
        psi = integral * rho
        inverse = 1 / rho - torch.tanh(psi - 0.8 * psi ** 2 + 4.85 * psi ** 3) / radius
    return 1 / inverse.clamp(min=1 / LARGEST)


@torch.no_grad()
def potential(b, recipe, rows=2000):
    """A batch from data.Molecules -> phi at every atom, kcal/mol/e."""
    out = torch.zeros_like(b["q"])
    for k in range(len(b["ids"])):
        atoms = torch.nonzero(b["batch"] == k)[:, 0]
        pos, q = b["pos"][atoms].double(), b["q"][atoms].double()
        B = born_radii(pos, b["z"][atoms], b["radius"][atoms].double(), recipe)
        phi = []
        for r in torch.arange(len(q), device=q.device).split(rows):
            d2 = torch.cdist(pos[r], pos) ** 2
            BB = B[r][:, None] * B
            phi.append(-K * (1 / torch.sqrt(d2 + BB * torch.exp(-d2 / (4 * BB)))) @ q)
        out[atoms] = torch.cat(phi).to(out)
    return out


def self_test():
    def check(name, ok, detail=""):
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")
        return bool(ok)

    def batch(pos, q, z, radius):
        return dict(pos=torch.tensor(pos), q=torch.tensor(q), z=torch.tensor(z), radius=torch.tensor(radius),
                    batch=torch.zeros(len(q), dtype=torch.long), ids=torch.zeros(1))

    ok = True
    ion = batch([[0.0, 0.0, 0.0]], [2.0], [8], [1.5])
    for recipe in RECIPES:
        ok &= check(f"{recipe}: one ion gives Born's formula", abs(float(potential(ion, recipe)) + K * 2 / (1.5 - OFFSET)) < 1e-3)
        pair = batch([[0.0, 0, 0], [500.0, 0, 0]], [0.0, 1.0], [8, 8], [1.5, 1.5])
        ok &= check(f"{recipe}: far apart it is -K q / r", abs(float(potential(pair, recipe)[0]) * 500 / K + 1) < 1e-4)
    # the integral by brute force, for an atom that overlaps it, one that is clear of it, and one that covers it
    for d, s in ((1.5, 1.2), (4.0, 1.2), (0.3, 2.5)):
        rho = 1.4
        x = torch.linspace(-d - s, d + s, 401, dtype=torch.float64)
        grid = torch.cartesian_prod(x, x, x)
        r = grid.norm(dim=1)
        inside = (r > rho) & ((grid - torch.tensor([d, 0, 0], dtype=torch.float64)).norm(dim=1) < s)
        brute = float((r[inside] ** -4).sum() * (x[1] - x[0]) ** 3 / (4 * torch.pi))
        pos = torch.tensor([[0.0, 0, 0], [d, 0, 0]], dtype=torch.float64)
        value = float(descreening(pos, torch.tensor([rho, rho], dtype=torch.float64), torch.tensor([s, s], dtype=torch.float64), torch.tensor([0])))
        ok &= check(f"integral, d = {d}, s = {s}", abs(value - brute) < 0.01 * brute, f"{value:.5f} against {brute:.5f}")
    print("all passed" if ok else "SOMETHING FAILED")


if __name__ == "__main__":
    self_test()
