"""Comparison with PBGNN, the published network for the same data (Wu, Zhu, Luo, JCTC 21, 9710, 2025).

    python pbgnn.py test                                       self-test: no proteins needed, downloads the weights
    python pbgnn.py compare --data PATH --model PATH           our model, PBGNN and Generalized Born, same molecules
    python pbgnn.py compare --data PATH --model PATH --test    with the test set: once, when all choices are made

    python pbgnn.py reproduce --data PATH                      PBGNN on its own test set, next to the paper's numbers
                                                               (our model is not run, so the test set stays unused)
    python pbgnn.py reproduce --data PATH --model PATH --test  the same table with our model in it: once, at the end

PBGNN is used exactly as released: the authors' weights, nothing trained here.  It is a message-passing network.  Each
atom starts from its charge alone; then five times over, every atom collects messages from all atoms within 15 A.  So
information travels up to 75 A, in steps of 15.  It never sees elements or radii, and it sees the charges inside the
network, so its potentials are not linear in them.

A fair comparison needs molecules that neither model was trained on:
    val, test           proteins (and nucleic_val, nucleic_test: DNA and RNA) that were held out for both models
    large               we never trained on any, but PBGNN trained on many of them.  They are shown separately, and only the
                        "unseen" ones are a fair test.
We left relatives of held-out molecules out of our training set; PBGNN did train on them, which can only help PBGNN.
PBGNN was trained on the potential weighted by |charge|, ours on the plain potential.  Both errors are shown.
"""

import argparse
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import gb
from data import COMMIT, FILE, Molecules, energies, published_split
from fmm import neighbours
from train import RESULTS

WEIGHTS = f"https://raw.githubusercontent.com/yxwu21/PBGNN/{COMMIT}/checkpoints/amber_pbsa/pbgnn_model.safetensors"
CUTOFF = 15.0  # A, the neighbour list of the released model
SMOOTH = 30.0  # A, the range of its cosine cutoff: messages are cut off at 15 A while still at half strength
LAYERS = 5


class PBGNN:
    def __init__(self, file=None, device="cpu"):
        from safetensors.torch import load

        if file is None:
            with urllib.request.urlopen(WEIGHTS, timeout=60) as f:
                content = f.read()
        else:
            content = Path(file).read_bytes()
        self.w = {name.removeprefix("pbgnn."): v.to(device) for name, v in load(content).items()}

    def linear(self, name, x):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def embed(self, q):
        """Waves of 64 different lengths in the charge."""
        rate = torch.exp(-math.log(10_000) / 63 * torch.arange(64, device=q.device))
        angle = (q * 1e4)[:, None] * rate
        return torch.cat([angle.sin(), angle.cos()], 1)

    @torch.no_grad()
    def potential(self, b, pairs=2 ** 18):
        """A batch from data.Molecules -> phi at every atom, kcal/mol/e."""
        i, j, r = neighbours(b["pos"], b["batch"], CUTOFF)
        offsets, widths = self.w["radial_basis.offsets"], self.w["radial_basis.widths"]
        x = self.linear("input_fn.2", F.gelu(self.linear("input_fn.0", self.embed(b["q"]))))
        for k in range(LAYERS):
            layer = f"interactions.{k}."
            message, total = self.linear(layer + "in2f", x), torch.zeros_like(x)
            for a, c, d in zip(i.split(pairs), j.split(pairs), r.split(pairs)):
                basis = torch.exp(-0.5 * ((d[:, None] - offsets) / widths) ** 2)
                weight = self.linear(layer + "filter_network.1", F.softplus(self.linear(layer + "filter_network.0", basis)) - math.log(2))
                weight = weight * (0.5 * torch.cos(math.pi * d / SMOOTH) + 0.5)[:, None]
                total.index_add_(0, a, message[c] * weight)
            x = x + self.linear(layer + "f2out.1", F.softplus(self.linear(layer + "f2out.0", total)) - math.log(2))
        return self.linear("output_fn.2", F.gelu(self.linear("output_fn.0", x)))[:, 0]


# -- comparison ------------------------------------------------------------------------------------------------------
COLUMNS = ("potential", "weighted", "predicted", "true", "seconds")


def measure(predict, data, ids):
    """Per molecule: RMSE of the potential, mean absolute error weighted by |charge|, both energies, and the time."""
    rows = []
    for i in ids:
        b = data.take(i[None])
        if data.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        phi = predict(b)
        if data.device == "cuda":
            torch.cuda.synchronize()
        seconds, off, size = time.perf_counter() - start, phi - b["phi"], b["q"].abs()
        rows.append([float(off.square().mean().sqrt()), float((size * off.abs()).sum() / size.sum()),
                     float(energies(b, phi)), float(energies(b, b["phi"])), seconds])
    return dict(zip(COLUMNS, np.array(rows).T))


def relative(e):
    return np.abs((e["predicted"] - e["true"]) / e["true"])


def interval(d, repeats=5000):
    """95% interval of the mean over molecules.  It does not cover the luck of one training run."""
    return np.quantile(d[np.random.default_rng(0).integers(0, len(d), (repeats, len(d)))].mean(1), [0.025, 0.975])


def fair_groups(data, published, test=False):
    groups = {s: data.split[s] for s in ("val", "nucleic_val") + (("test", "nucleic_test") if test else ())}
    for s in ("large",):
        seen = torch.tensor([published[data.names[i]] == "train" for i in data.split[s].tolist()], dtype=torch.bool, device=data.device)
        groups[f"{s}, unseen"], groups[f"{s}, PBGNN saw"] = data.split[s][~seen], data.split[s][seen]
    return {name: ids for name, ids in groups.items() if len(ids)}


@torch.no_grad()
def compare(file, model_file, out, weights=None, test=False, few=None):
    from schnet import Model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Molecules(file, device)
    state = torch.load(model_file, map_location=device, weights_only=True)
    model = Model(state["run"]["kind"], **state["run"]["options"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    ours, theirs = f"ours ({state['run']['kind']})", "PBGNN"
    predict = {ours: lambda b: model(b) * data.scale, theirs: PBGNN(weights, device).potential,
               "Gen. Born (HCT)": lambda b: gb.potential(b, "HCT"), "Gen. Born (OBC)": lambda b: gb.potential(b, "OBC")}
    groups = fair_groups(data, published_split(), test)
    if few:
        random = torch.Generator().manual_seed(0)
        groups = {g: ids[torch.randperm(len(ids), generator=random)[:few].to(device)] for g, ids in groups.items()}
    for f in predict.values():  # the first call on a GPU is slow
        f(data.take(data.split["val"][:1]))

    error = {}
    for g, ids in groups.items():
        error[g] = {name: measure(f, data, ids) for name, f in predict.items()}
        print(f"\n{g}: {len(ids)} molecules, {int(data.count[ids].min()):,} to {int(data.count[ids].max()):,} atoms")
        print(f"{'':18s}{'potential':>11s}{'|q|-weighted':>14s}{'energy, mean':>14s}{'median':>9s}{'kcal/mol':>10s}{'s/molecule':>12s}")
        for name, e in error[g].items():
            print(f"{name:18s}{e['potential'].mean():11.2f}{e['weighted'].mean():14.2f}{relative(e).mean():14.2%}{np.median(relative(e)):9.2%}"
                  f"{np.abs(e['predicted'] - e['true']).mean():10.1f}{e['seconds'].mean():12.3f}")
        a, b = error[g][ours], error[g][theirs]
        for what, x, y, unit in (("potential", a["potential"], b["potential"], 1), ("|q|-weighted", a["weighted"], b["weighted"], 1),
                                 ("energy, %", relative(a), relative(b), 100)):
            low, high = interval(x - y) * unit
            verdict = "ours better" if high < 0 else "PBGNN better" if low > 0 else "no clear difference"
            print(f"   ours minus PBGNN, {what:13s} {(x - y).mean() * unit:8.2f} ({low:.2f} to {high:.2f}), ours better on {(x < y).mean():.0%}:  {verdict}")
        sys.stdout.flush()

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{f"{g}/{name}/{c}": v for g, each in error.items() for name, e in each.items() for c, v in e.items()},
             **{f"{g}/atoms": data.count[ids].cpu().numpy() for g, ids in groups.items()})
    print(f"\nwrote {out}.  Errors in kcal/mol/e, averaged over molecules; intervals cover the choice of molecules only.")


PAPER = {  # energy error in %, Table 2 of the paper: lower quartile, median, upper quartile, mean, standard deviation
    "PBGNN": (1.10, 2.59, 5.17, 3.82, 3.71), "Gen. Born (HCT)": (1.94, 3.18, 5.65, 4.19, 3.21), "Gen. Born (OBC)": (2.09, 3.54, 4.66, 3.57, 1.98)}
PAPER_MAE = 151.5  # kcal/mol, PBGNN, Table 3


def reproduce(file, weights=None, model_file=None):
    """Does PBGNN, as run here, give the accuracy its authors report?  Same weights, same molecules, same measure."""
    from schnet import Model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, published = Molecules(file, device), published_split()
    ids = torch.tensor([i for i, name in enumerate(data.names) if published[name] == "test"], device=device)
    print(f"the published test set: {len(ids)} molecules, {int(data.count[ids].min()):,} to {int(data.count[ids].max()):,} atoms")
    print(f"{'energy error, %':30s}{'quartile':>10s}{'median':>9s}{'quartile':>10s}{'mean':>8s}{'sd':>8s}", flush=True)
    predict = {"PBGNN": PBGNN(weights, device).potential, "Gen. Born (HCT)": lambda b: gb.potential(b, "HCT"),
               "Gen. Born (OBC)": lambda b: gb.potential(b, "OBC")}
    if model_file is not None:
        state = torch.load(model_file, map_location=device, weights_only=True)
        model = Model(state["run"]["kind"], **state["run"]["options"]).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        predict["ours"] = torch.no_grad()(lambda b: model(b) * data.scale)
    for name, f in predict.items():
        e = measure(f, data, ids)
        r = relative(e) * 100
        for where, row in (("here", (*np.quantile(r, [0.25, 0.5, 0.75]), r.mean(), r.std())), ("paper", PAPER.get(name))):
            if row is None:
                continue
            print(f"{name + ', ' + where:30s}{row[0]:10.2f}{row[1]:9.2f}{row[2]:10.2f}{row[3]:8.2f}{row[4]:8.2f}")
        if name in ("PBGNN", "ours"):
            truth, off = e["true"], e["predicted"] - e["true"]
            print(f"   mean absolute error {np.abs(off).mean():.1f} kcal/mol{f' (paper {PAPER_MAE})' if name == 'PBGNN' else ''},  "
                  f"R2 {1 - (off ** 2).sum() / ((truth - truth.mean()) ** 2).sum():.3f}{' (paper 0.995)' if name == 'PBGNN' else ''}")
        sys.stdout.flush()


# -- self-test -------------------------------------------------------------------------------------------------------
def self_test(weights=None):
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")

    net, g = PBGNN(weights), torch.Generator().manual_seed(0)
    check("all weights are the expected ones", len(net.w) == 8 + 9 * LAYERS + 3 and net.w["cutoff_fn.cutoff"].item() == SMOOTH)
    n = 300
    b = dict(pos=torch.rand(n, 3, generator=g) * 25, q=torch.randn(n, generator=g) * 0.4, batch=(torch.arange(n) >= 100).long())
    phi = net.potential(b)
    check("finite", phi.isfinite().all())
    Q = torch.linalg.qr(torch.randn(3, 3, generator=g))[0]
    size = phi.abs().mean()
    turned = net.potential(dict(b, pos=b["pos"] @ Q + 3))
    check("moving and turning the molecule changes nothing", (turned - phi).abs().max() < 2e-3 * size, f"{(turned - phi).abs().max() / size:.1e}")
    alone = net.potential({k: v[:100] for k, v in b.items()})
    check("molecules in a batch do not see each other", (alone - phi[:100]).abs().max() < 1e-3 * size)
    check("the size of the pieces does not matter", (net.potential(b, pairs=1000) - phi).abs().max() < 1e-3 * size)
    print(f"{sum(results)}/{len(results)} checks passed")
    return all(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("test", "compare", "reproduce"))
    p.add_argument("--data", default=str(FILE), help="path of molecules.pt")
    p.add_argument("--model", default=str(RESULTS / "fmm_s0" / "best.pt"), help="path of our trained model")
    p.add_argument("--weights", help="path of pbgnn_model.safetensors; downloaded if not given")
    p.add_argument("--out", default=str(RESULTS / "pbgnn.npz"))
    p.add_argument("--few", type=int, help="only this many random molecules of each group, for a quick look")
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    if a.command == "test":
        sys.exit(0 if self_test(a.weights) else 1)
    if a.command == "reproduce":
        reproduce(a.data, a.weights, a.model if a.test else None)
        sys.exit()
    compare(a.data, a.model, a.out, a.weights, a.test, a.few)
