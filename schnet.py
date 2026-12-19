"""Predicts the potential that the polarised water puts on every atom of a molecule.

The potential is proportional to the charges, phi_i = sum_j R_ij q_j, and R depends only on the shape of the molecule.
There is no formula for R.  The model learns it in three parts:

    R_ij = self(i)  (for j = i)                             the atom's own polarisation of the water
         + near(i, j)                                       pairs closer than 6 A
         + sum over channels c of  w_c(i) K_c(r_ij) w_c(j)  all pairs: learned kernels K_c, summed by the multipole method

self, near and the weights w are read off atom features h.  These come from message passing over the shape alone (elements,
radii, positions) and never see a charge.  So phi is exactly linear in the charges and R is exactly symmetric, as in the
physics (with the multipole method, symmetric up to the rounding of the numbers).

    kind      message passing reaches      potential reaches
    local     6 A per layer                6 A               a purely local network
    cut       15 A per layer               15 A              exactly the fmm model, with every sum stopped at 15 A
    fmm       the whole molecule           the whole molecule
    direct    the whole molecule           the whole molecule, all pairs summed: what the multipole approximation costs

cut, fmm and direct have the same parameters, so they differ in nothing but the range and the way of summing.

The local convolution is SchNet's (Schuett et al., 2017).  The dense and residual layers around the long-range block
follow Ewald message passing (Kosmala, Gasteiger, Gao, Guennemann, ICML 2023; github.com/arthurkosmala/ewaldmp;
Hippocratic License 3.0).

Run `python schnet.py` for the self-test.
"""

import math

import torch
from torch import nn

from fmm import RadialKernel, Tree, all_pairs, cluster, neighbours, pair_sum, random_rotation
from fmm import fmm as multipole_sum

KINDS = ("local", "cut", "fmm", "direct")


# -- layers ----------------------------------------------------------------------------------------------------------
class Gaussians(nn.Module):
    """Distances -> n Gaussians evenly spaced between 0 and stop."""

    def __init__(self, stop, n):
        super().__init__()
        self.register_buffer("centre", torch.linspace(0, stop, n))
        self.sharpness = -0.5 / (stop / (n - 1)) ** 2

    def forward(self, r):
        return torch.exp(self.sharpness * (r[:, None] - self.centre) ** 2)


def softplus(x):
    return nn.functional.softplus(x) - math.log(2.0)


def cosine_cutoff(r, cutoff):
    return 0.5 * (torch.cos(math.pi * r.clamp(max=cutoff) / cutoff) + 1)


class Convolution(nn.Module):
    """SchNet interaction: sum over neighbours of (their features) x (a learned function of the distance)."""

    def __init__(self, hidden, filters, gaussians, cutoff):
        super().__init__()
        self.cutoff = cutoff
        self.filter1, self.filter2 = nn.Linear(gaussians, filters), nn.Linear(filters, filters)
        self.down, self.up = nn.Linear(hidden, filters, bias=False), nn.Linear(filters, hidden)
        self.out = nn.Linear(hidden, hidden)
        for layer in (self.filter1, self.filter2, self.down, self.up, self.out):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, h, near):
        w = self.filter2(softplus(self.filter1(near["gaussians"]))) * cosine_cutoff(near["r"], self.cutoff)[:, None]
        x = self.down(h)
        x = torch.zeros_like(x).index_add(0, near["i"], x[near["j"]] * w)
        return self.out(softplus(self.up(x)))


def dense(n_in, n_out):
    """Linear layer without bias, started from a standardised orthogonal matrix (as in GemNet)."""
    layer = nn.Linear(n_in, n_out, bias=False)
    with torch.no_grad():
        W = nn.init.orthogonal_(layer.weight)
        var, mean = torch.var_mean(W, dim=1, unbiased=True, keepdim=True)
        W.copy_((W - mean) / (var + 1e-6).sqrt() / math.sqrt(n_in))
    return layer


def silu(x):
    return nn.functional.silu(x) / 0.6


class Residual(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.a, self.b = dense(n, n), dense(n, n)

    def forward(self, x):
        return (x + silu(self.b(silu(self.a(x))))) / math.sqrt(2)


# -- sums over many atoms --------------------------------------------------------------------------------------------
class Stopped:
    """A kernel that goes smoothly to zero at r = reach."""

    def __init__(self, kernel, reach):
        self.kernel, self.reach = kernel, reach

    def radial(self, s, order):
        assert order == 0
        return self.kernel.radial(s, 0) * cosine_cutoff(torch.sqrt(2 * s), self.reach)[:, None, None]


def long_sum(g, kernel, q):
    """V_ic = sum_{j != i} K_c(r_ij) q_jc, summed in the way that the kind of model asks for."""
    if "tree" in g:
        return multipole_sum(g["tree"], g["pos"], kernel, q, degree=g["degree"], field=False)[0]
    if g["reach"] is not None:
        kernel = Stopped(kernel, g["reach"])
    return pair_sum(g["pos"], *g["pairs"], kernel, q, field=False)[0]


class ShapeBlock(nn.Module):
    """Tells each atom about the molecule around it, for instance how deeply it is buried: learned densities, summed with
    learned kernels.  The kernels fall off as r^-4 or faster, so that the sums converge and do not keep growing with
    the size of the molecule; what is learned on small proteins can then hold for large ones."""

    ON = 3.0  # A: the kernels are switched off at bonded distances, which the convolution handles
    SCALE = 0.01  # the sums run over hundreds of atoms; this keeps the signal about as large as h

    def __init__(self, hidden, channels, residuals=2):
        super().__init__()
        self.before, self.density = Residual(hidden), dense(hidden, channels)
        self.kernel = RadialKernel(channels, powers=((4, 2.0), (4, 6.0), (6, 4.0)), gaussians=(4.0, 8.0), on=self.ON).float()
        self.up, self.first = dense(channels, hidden), dense(hidden, hidden)
        self.rest = nn.Sequential(*[Residual(hidden) for _ in range(residuals)])

    def forward(self, h, g):
        V = long_sum(g, self.kernel, self.density(self.before(h)))
        return self.rest(silu(self.first(self.up(self.SCALE * V))))


# -- the model -------------------------------------------------------------------------------------------------------
class Model(nn.Module):
    """forward: a batch from data.Molecules -> phi / scale at every atom."""

    ON = 3.0
    # 1/r with several softenings, as charges deep inside respond more weakly than charges at the surface
    POWERS, GAUSSIANS = ((1, 1.0), (1, 4.0), (1, 8.0), (3, 2.0), (3, 6.0)), (2.0, 4.0, 8.0)

    def __init__(self, kind, hidden=128, filters=64, layers=3, gaussians=64, cutoff=6.0, reach=15.0, densities=16,
                 channels=32, width=3.0, near=2, degree=2):
        super().__init__()
        assert kind in KINDS, f"kind must be one of {KINDS}"
        self.kind, self.cutoff, self.reach = kind, cutoff, reach
        self.width, self.near_cells, self.degree = width, near, degree
        self.element, self.radius = nn.Embedding(20, hidden), nn.Linear(1, hidden)
        self.gaussians = Gaussians(cutoff, gaussians)
        self.convolution = nn.ModuleList([Convolution(hidden, filters, gaussians, cutoff) for _ in range(layers)])
        self.self_term = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.pair_weight, self.pair_distance = nn.Linear(hidden, filters), nn.Linear(gaussians, filters)
        if kind != "local":
            self.shape = nn.ModuleList([ShapeBlock(hidden, densities) for _ in range(layers)])
            self.weight = nn.Linear(hidden, channels)
            self.kernel = RadialKernel(channels, powers=self.POWERS, gaussians=self.GAUSSIANS, scale=0.02,
                                       on=self.ON).float()
            with torch.no_grad():  # start with all atoms alike
                self.weight.weight.mul_(0.1)
                self.weight.bias.fill_(1.0)

    def geometry(self, b):
        """Everything that depends only on the positions, computed once for all layers."""
        pos, batch = b["pos"], b["batch"]
        i, j, r = neighbours(pos, batch, self.cutoff)
        g = dict(pos=pos, near=dict(i=i, j=j, r=r, gaussians=self.gaussians(r)), reach=None, degree=self.degree)
        if self.kind == "fmm":
            g["tree"] = Tree(pos, batch, width=self.width, near=self.near_cells)
        elif self.kind == "direct":
            g["pairs"] = all_pairs(batch)
        elif self.kind == "cut":
            g["pairs"], g["reach"] = neighbours(pos, batch, self.reach)[:2], self.reach
        return g

    def features(self, b, g):
        h = self.element(b["z"]) + self.radius(b["radius"][:, None])
        for k, convolution in enumerate(self.convolution):
            local = convolution(h, g["near"])
            h = (h + local) / math.sqrt(2) if self.kind == "local" else (h + local + self.shape[k](h, g)) / math.sqrt(3)
        return h

    def forward(self, b):
        g = self.geometry(b)
        h, q, near = self.features(b, g), b["q"], g["near"]
        phi = self.self_term(h)[:, 0] * q
        a = self.pair_weight(h)
        pair = self.pair_distance(near["gaussians"]) * cosine_cutoff(near["r"], self.cutoff)[:, None]
        a_i = torch.zeros_like(a).index_add(0, near["i"], pair * (a * q[:, None])[near["j"]])
        phi = phi + (a * a_i).sum(-1)
        if self.kind != "local":
            w = self.weight(h)
            phi = phi + (w * long_sum(g, self.kernel, w * q[:, None])).sum(-1)
        return phi


def parameters(model):
    return sum(p.numel() for p in model.parameters())


# -- self-test -------------------------------------------------------------------------------------------------------
def self_test():
    gen = torch.Generator().manual_seed(0)
    sizes = [60, 300, 900]

    def batch_of(parts):
        return dict(pos=torch.cat([p["pos"] for p in parts]), batch=torch.cat([torch.full((len(p["q"]),), k) for k, p in enumerate(parts)]),
                    **{key: torch.cat([p[key] for p in parts]) for key in ("z", "q", "radius")})

    parts = [dict(pos=cluster(n, gen), z=torch.tensor([1, 6, 7, 8])[torch.randint(0, 4, (n,), generator=gen)],
                  q=torch.randn(n, generator=gen, dtype=torch.float64) * 0.4, radius=1 + torch.rand(n, generator=gen, dtype=torch.float64))
             for n in sizes]
    b = batch_of(parts)
    R, move = random_rotation(gen), torch.tensor([3.0, -7.0, 11.0], dtype=torch.float64)
    order = torch.randperm(len(b["q"]), generator=gen)
    q1, q2 = torch.randn(2, len(b["q"]), generator=gen, dtype=torch.float64)
    # one charge at the end of a long molecule: which atoms feel it?
    line = batch_of([dict(parts[1], pos=parts[1]["pos"] * torch.tensor([4.0, 0.7, 0.7]))])
    first = line["pos"][:, 0].argmin()
    away = (line["pos"] - line["pos"][first]).norm(dim=-1)

    def change(x, y):
        return float((x - y).abs().max() / y.std())

    ok, reference = True, {}
    print("largest change of the potential, relative to its spread (untrained, double precision)")
    print(f"{'kind':>8s} {'parameters':>10s} {'shift':>8s} {'reorder':>8s} {'alone':>8s} {'rotate':>8s} {'linear':>8s} {'symmetry':>8s}  reach")
    for kind in KINDS:
        torch.manual_seed(0)
        model = Model(kind).double()
        phi = model(b)
        phi.square().sum().backward()
        grads = all(p.grad is not None and bool((p.grad != 0).any()) for p in model.parameters())
        with torch.no_grad():
            p1, p2 = model({**b, "q": q1}), model({**b, "q": q2})
            result = [change(model({**b, "pos": b["pos"] + move}), phi),
                      change(model({key: v[order] for key, v in b.items()}), phi[order]),
                      change(model(batch_of([parts[1]])), phi[b["batch"] == 1]),
                      change(model({**b, "pos": b["pos"] @ R.T}), phi),
                      change(model({**b, "q": 2 * q1 - 3 * q2}), 2 * p1 - 3 * p2),
                      float(abs(q2 @ p1 - q1 @ p2) / (p1.norm() * q2.norm()))]
            single = torch.zeros(len(away), dtype=torch.float64)
            single[first] = 1
            reach = float(away[model({**line, "q": single}).abs() > 1e-12].max())
        reference[kind] = phi.detach()
        limits = [1e-6, 1e-6, 1e-6, 3e-2 if kind == "fmm" else 1e-6, 1e-6, 1e-6]
        expected = dict(local=6.0, cut=15.0).get(kind, float(away.max()) + 1e-6)
        good = grads and all(c < limit for c, limit in zip(result, limits)) and 0.6 * expected < reach <= expected
        ok &= good
        print(f"{kind:>8s} {parameters(model):10,d} " + " ".join(f"{c:8.1e}" for c in result)
              + f"  {reach:.1f} of {float(away.max()):.1f} A  {'PASS' if good else 'FAIL'}{'' if grads else ' (missing gradients)'}")
    same = change(reference["fmm"], reference["direct"])
    ok &= same < 3e-2
    print(f"fmm against direct with the same weights: {same:.1e}  {'PASS' if same < 3e-2 else 'FAIL'}")
    print("all passed" if ok else "SOMETHING FAILED")


if __name__ == "__main__":
    self_test()
