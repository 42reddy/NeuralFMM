"""Electrostatic potentials of proteins in water: the AMBER/PBSA benchmark (Wu, Zenodo 15867553, CC BY 4.0).

Each atom of a molecule has a charge.  The charges polarise the water around the molecule, and the polarised water puts
a potential phi on every atom.  phi was computed by solving the Poisson equation on a 0.35 A grid, with permittivity 1
inside the molecule, 80 outside and no salt, and is what we want to predict.  Units: A, e, kcal/mol/e; the solvation
energy is sum(q phi) / 2.

Download Archive.zip (5.1 GB) from https://zenodo.org/records/15867553, then

    python data.py prepare path/to/Archive.zip    read it once (no need to unzip), write data/molecules.pt
    python data.py stats [path/to/molecules.pt]   sizes, potentials, and how much of them is long range
    python data.py test                           self-test on made-up molecules, no download needed

Splits:
    train                       proteins, protein complexes, DNA and RNA of at most LARGE atoms
    val, test                   proteins and complexes of at most LARGE atoms
    nucleic_val, nucleic_test   DNA and RNA
    large                       all proteins and complexes above LARGE atoms: never trained on, tests larger sizes
The division is the one published with PBGNN (data_split.json in github.com/yxwu21/PBGNN), except that training molecules
that are close relatives of a held-out molecule are left out.

Positions in the archive are rounded to the solver's grid, so each coordinate is off by up to 0.175 A.
"""

import gzip
import json
import pickle
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

FILE = Path("data/molecules.pt")
SPLITS = ("train", "val", "nucleic_val", "test", "nucleic_test", "large")
GROUPS = ("protein_test", "protein_protein_test", "nucleicacidtest")  # folders in the archive
PUBLISHED_SPLIT = "https://raw.githubusercontent.com/yxwu21/PBGNN/{}/checkpoints/amber_pbsa/data_split.json"
COMMIT = "e9da59e9301711e05593f207e1559844fdbb4b42"
LARGE = 4000  # atoms
RELATED = 0.5  # two molecules are relatives if they share this fraction of their runs of residues
RUN = {"protein": 4, "nucleic": 8}  # residues in a run; DNA and RNA have only 4 letters, so short runs agree by chance
COULOMB = 332.05  # kcal A / (mol e^2)

NUMBER = {"H": 1, "C": 6, "N": 7, "O": 8, "P": 15, "S": 16}
RADIUS = {"C": 1.7, "N": 1.55, "O": 1.5, "P": 1.85, "S": 1.8}  # AMBER's "mbondi" radii
RADIUS_H = {"C": 1.3, "N": 1.3, "O": 0.8, "S": 0.8}  # hydrogen, by the atom it is bonded to
SAME_RESIDUE = {"HIE": "HIS", "HID": "HIS", "HIP": "HIS", "CYX": "CYS", "CYM": "CYS", "ASH": "ASP", "GLH": "GLU", "LYN": "LYS"}


# -- reading ---------------------------------------------------------------------------------------------------------
class ArraysOnly(pickle.Unpickler):
    """Unpickling a downloaded file can run any code; this reads numpy arrays and refuses everything else."""

    def find_class(self, module, name):
        if module.split(".")[0] == "numpy" and name in ("_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def elements(names):
    """PDB atom names -> elements.  Digits can come first (1HD2); CA is an alpha carbon, not calcium."""
    found = np.array([name.lstrip("0123456789")[:1] for name in names])
    unknown = sorted(set(found) - set(NUMBER))
    if unknown:
        raise ValueError(f"unknown elements {unknown}")
    return found


def mbondi_radii(element, pos):
    heavy = np.nonzero(element != "H")[0]
    bonded = element[heavy[cKDTree(pos[heavy]).query(pos)[1]]]  # the nearest heavy atom
    return np.array([RADIUS_H[b] if e == "H" else RADIUS[e] for e, b in zip(element, bonded)])


def read_molecule(stream):
    """One *_sparse.pkl.gz file -> dict with pos, q, phi, z, radius (one row per atom) and the residue sequence."""
    with gzip.open(stream) as f:
        raw = ArraysOnly(f).load()
    names, residues = raw["atom_type"].tolist(), raw["atom_struct"].tolist()
    pos = raw["atom_grid_loc"] * float(raw["grid_space"])
    element = elements(names)
    # every amino acid has one atom called N, every nucleotide one called C1'
    sequence = [SAME_RESIDUE.get(r, r) for name, r in zip(names, residues) if name == "N"]
    sequence = sequence or [letter(r) for name, r in zip(names, residues) if name == "C1'"]
    return dict(pos=pos - pos.mean(0), q=raw["atom_charge"].ravel(), phi=raw["atom_potential"].ravel(),
                z=np.array([NUMBER[e] for e in element]), radius=mbondi_radii(element, pos), sequence=sequence)


def letter(nucleotide):
    """DA5, RA, RA3 -> A.  DNA and RNA count as the same (U as T), and modified bases as the base they come from."""
    return nucleotide.rstrip("35")[-1].replace("U", "T")


# -- splits ----------------------------------------------------------------------------------------------------------
def published_split():
    """{molecule name: 'train', 'val' or 'test'} as used for PBGNN."""
    with urllib.request.urlopen(PUBLISHED_SPLIT.format(COMMIT), timeout=60) as f:
        splits = json.load(f)["splits"]
    # entries look like datasets/amber_pbsa/<group>/<name>/<name>_sparse.pkl.gz
    return {"/".join(path.split("/")[2:4]): dict(eval="val").get(part, part) for part, paths in splits.items() for path in paths}


def relatives(sequences, others, k):
    """For each sequence: the largest share of runs of k residues it has in common with one of the others."""
    def runs(s):
        return {tuple(s[i:i + k]) for i in range(len(s) - k + 1)}

    others = [r for r in map(runs, others) if r]
    return np.array([max((len(a & b) / min(len(a), len(b)) for b in others), default=0.0) if a else 0.0
                     for a in map(runs, sequences)])


def make_splits(names, count, sequences, published, large=LARGE):
    nucleic = np.array([n.startswith("nucleic") for n in names])
    part = np.array([published[n] for n in names], dtype=object)
    part[~nucleic & (count > large)] = "large"
    part[nucleic & (part == "train") & (count > large)] = "left out"  # so that nothing above `large` is trained on
    for kind, member in (("protein", ~nucleic), ("nucleic", nucleic)):
        train, held_out = np.nonzero(member & (part == "train"))[0], np.nonzero(member & np.isin(part, ["val", "test", "large"]))[0]
        close = relatives([sequences[i] for i in train], [sequences[i] for i in held_out], RUN[kind]) >= RELATED
        part[train[close]] = "left out"
    for s in ("val", "test"):
        part[nucleic & (part == s)] = f"nucleic_{s}"
    return part.astype(str)


# -- prepare ---------------------------------------------------------------------------------------------------------
def prepare(archive, target=FILE, published=None, large=LARGE):
    published = published or published_split()
    molecules, names, skipped = [], [], []
    with zipfile.ZipFile(archive) as z:
        files = sorted(f for f in z.namelist() if f.startswith("amber_pbsa/") and f.endswith("_sparse.pkl.gz"))
        for k, f in enumerate(files):
            name = "/".join(f.split("/")[1:3])
            try:
                with z.open(f) as stream:
                    molecules.append(read_molecule(stream))
                names.append(name)
            except ValueError as problem:
                print(f"  leaving out {name}: {problem}")
                skipped.append(name)
            if (k + 1) % 100 == 0:
                print(f"  read {k + 1} of {len(files)}", flush=True)
    assert set(names) | set(skipped) == set(published), "the archive and the published split hold different molecules"
    for name, m in zip(names, molecules):
        n = len(m["pos"])
        assert all(len(m[key]) == n and np.isfinite(m[key]).all() for key in ("pos", "q", "phi")), f"bad numbers in {name}"

    count = np.array([len(m["pos"]) for m in molecules])
    part = make_splits(names, count, [m["sequence"] for m in molecules], published, large)
    flat = {key: np.concatenate([m[key] for m in molecules]) for key in ("z", "pos", "q", "radius", "phi")}
    # phi is proportional to the charges, so it is scaled but not shifted; every training protein counts the same.  DNA and
    # RNA are not counted, so that the scale does not depend on whether they are trained on
    scale = np.sqrt(np.mean([np.mean(m["phi"] ** 2) for n, m, p in zip(names, molecules, part)
                             if p == "train" and not n.startswith("nucleic")]))

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict({key: torch.tensor(v, dtype=torch.int64 if key == "z" else torch.float32) for key, v in flat.items()},
                    count=torch.tensor(count), names=names, scale=float(scale),
                    **{s: torch.tensor(np.nonzero(part == s)[0]) for s in SPLITS}), target)
    print(f"{len(names)} molecules, {count.sum():,} atoms;  " + ",  ".join(f"{s} {(part == s).sum()}" for s in SPLITS)
          + f";  relatives left out of train: {(part == 'left out').sum()}")
    print(f"wrote {target} ({target.stat().st_size / 1e6:.0f} MB)")
    return part


# -- batches ---------------------------------------------------------------------------------------------------------
class Molecules:
    """The data set on one device.  phi is in kcal/mol/e; phi / scale is what a network should be trained on."""

    def __init__(self, file=FILE, device="cpu"):
        data = torch.load(file, weights_only=True)
        self.atoms = {key: data[key].to(device) for key in ("z", "pos", "q", "radius", "phi")}
        self.count = data["count"].to(device)
        self.first = torch.cumsum(self.count, 0) - self.count
        self.split = {s: data[s].to(device) for s in SPLITS}
        self.names, self.scale, self.device = data["names"], data["scale"], device

    def take(self, ids):
        """Molecules `ids` -> dict of z, pos, q, radius, phi and batch (one row per atom) and ids."""
        count = self.count[ids]
        batch = torch.repeat_interleave(torch.arange(len(ids), device=self.device), count)
        within = torch.arange(len(batch), device=self.device) - (torch.cumsum(count, 0) - count)[batch]
        rows = self.first[ids][batch] + within
        return dict({key: v[rows] for key, v in self.atoms.items()}, batch=batch, ids=ids)

    def batches(self, name, atoms=10_000, generator=None):
        """One pass over a split, with at most `atoms` atoms per batch (a larger molecule gets a batch of its own).
        Shuffled if a (CPU) generator is given."""
        ids = self.split[name].cpu()
        if generator is not None:
            ids = ids[torch.randperm(len(ids), generator=generator)]
        batch, total = [], 0
        for i, n in zip(ids.tolist(), self.count.cpu()[ids].tolist()):
            if batch and total + n > atoms:
                yield self.take(torch.tensor(batch, device=self.device))
                batch, total = [], 0
            batch.append(i)
            total += n
        if batch:
            yield self.take(torch.tensor(batch, device=self.device))


def energies(b, phi):
    """Solvation energy of each molecule of a batch, kcal/mol."""
    return 0.5 * torch.zeros(len(b["ids"]), device=phi.device).index_add(0, b["batch"], b["q"] * phi)


# -- how much is long range ------------------------------------------------------------------------------------------
def stats(file=FILE, sample=40):
    data = Molecules(file)
    n = data.count.double()
    print(f"phi is divided by {data.scale:.1f} kcal/mol/e for training\n")
    print(f"{'':>12s} {'':>9s} {'atoms per molecule':^24s} {'net charge':^14s} {'phi (kcal/mol/e)':^20s} {'from beyond (std)':>18s}")
    print(f"{'split':>12s} {'molecules':>9s} {'smallest':>8s} {'median':>7s} {'largest':>7s} {'lowest':>7s} {'highest':>7s}"
          f" {'mean':>9s} {'std':>9s} {'15 A':>9s} {'30 A':>8s}")
    for s in SPLITS:
        ids = data.split[s]
        if len(ids) == 0:
            continue
        everything = data.take(ids)
        Q = torch.zeros(len(ids)).index_add(0, everything["batch"], everything["q"])
        few = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))[:sample]]
        far = {15: [], 30: []}
        for i in few:
            m = data.take(i[None])
            for rows in torch.arange(len(m["q"])).split(2000):
                r = torch.cdist(m["pos"][rows], m["pos"])
                for R in far:
                    far[R].append(-COULOMB * (1 - 1 / 80) * torch.where(r > R, 1 / r.clamp(min=1), 0) @ m["q"])
        phi = everything["phi"]
        print(f"{s:>12s} {len(ids):9d} {n[ids].min():8.0f} {n[ids].median():7.0f} {n[ids].max():7.0f} {Q.min():7.0f} {Q.max():7.0f}"
              f" {phi.mean():9.1f} {phi.std():9.1f} {torch.cat(far[15]).std():9.1f} {torch.cat(far[30]).std():8.1f}")
    print("\nfrom beyond R: the part of phi due to charges further than R away, estimated with the far limit of the water's"
          f"\nresponse, -(1 - 1/80) q / r.  At most {sample} molecules per split.")


# -- self-test -------------------------------------------------------------------------------------------------------
def self_test():
    import tempfile

    rng = np.random.default_rng(0)
    results = []

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")

    atoms = [("N", 0.0, 0.0), ("H", 0.0, 1.05), ("CA", 1.4, 0.0), ("1HA", 1.4, 1.05), ("OG", 2.8, 0.0), ("HG", 2.8, 1.05), ("SD", 4.55, 0.0)]

    def protein(sequence):
        """Residues along x on the 0.35 A grid, all with the same made-up atoms."""
        rows = [(name, residue, x + 7 * k, y) for k, residue in enumerate(sequence) for name, x, y in atoms]
        loc = np.round(np.array([[x, y, 0] for _, _, x, y in rows]) / 0.35).astype(np.int32)
        return dict(grid_space=0.35, atom_grid_loc=loc + 20, atom_type=np.array([r[0] for r in rows]),
                    atom_struct=np.array([r[1] for r in rows]), atom_charge=rng.normal(size=len(rows)),
                    atom_potential=rng.normal(size=len(rows)) * 50)

    acids = ["ALA", "GLY", "LEU", "HIE", "SER", "VAL", "LYS", "ASP"]
    raw, published = {}, {}
    for k in range(40):
        group = GROUPS[k % 2] if k < 35 else GROUPS[2]
        length = 100 if k in (5, 18) else int(rng.integers(8, 40))
        raw[f"{group}/M{k}"] = protein(list(rng.choice(acids, length)))
        published[f"{group}/M{k}"] = "train" if k < 20 or k >= 37 else "val" if k < 25 else "test"
    test_sequence = raw[f"{GROUPS[1]}/M27"]["atom_struct"][::len(atoms)].tolist()
    raw[f"{GROUPS[0]}/M2"] = protein(["GLY"] + ["HIP" if r == "HIE" else r for r in test_sequence])  # a relative in train

    for k in range(35, 40):  # DNA: the sequence is read from the atoms called C1'
        raw[f"{GROUPS[2]}/M{k}"] = dna = protein(["D" + x for x in rng.choice(list("ACGT"), 30)])
        dna["atom_type"] = np.array(["C1'" if a == "N" else "P" if a == "SD" else a for a in dna["atom_type"]])
    twin, original = raw[f"{GROUPS[2]}/M39"], raw[f"{GROUPS[2]}/M35"]
    twin["atom_struct"] = np.array([r.replace("D", "R").replace("T", "U") for r in original["atom_struct"]])  # its RNA version

    with tempfile.TemporaryDirectory() as folder:
        archive, target = Path(folder) / "Archive.zip", Path(folder) / "molecules.pt"
        with zipfile.ZipFile(archive, "w") as z:
            for name, m in raw.items():
                z.writestr(f"amber_pbsa/{name}/{name.split('/')[1]}_sparse.pkl.gz", gzip.compress(pickle.dumps(m)))
                z.writestr(f"__MACOSX/amber_pbsa/{name}/._{name.split('/')[1]}_sparse.pkl.gz", b"junk")
            z.writestr("pbsmall/x/x_sparse.pkl.gz", b"junk")
        part = prepare(archive, target, published, large=600)
        data = Molecules(target)

        print("reading")
        ok = True
        for k, name in enumerate(data.names):
            m = data.take(torch.tensor([k]))
            pos = raw[name]["atom_grid_loc"] * 0.35
            ok &= bool(np.allclose(m["pos"], pos - pos.mean(0), atol=1e-4) and np.allclose(m["q"], raw[name]["atom_charge"])
                       and np.allclose(m["phi"], raw[name]["atom_potential"], atol=1e-4))
        check("positions, charges and potentials survive", ok)
        one = data.take(torch.tensor([data.names.index(f"{GROUPS[0]}/M0")]))
        check("elements", one["z"][:7].tolist() == [7, 1, 6, 1, 8, 1, 16])
        check("radii", np.allclose(one["radius"][:7], [1.55, 1.3, 1.7, 1.3, 1.5, 0.8, 1.8]))
        try:
            ArraysOnly(__import__("io").BytesIO(pickle.dumps(print))).load()
            check("a pickle with code in it is refused", False)
        except pickle.UnpicklingError:
            check("a pickle with code in it is refused", True)

        print("splits")
        named = {s: {data.names[i] for i in data.split[s]} for s in SPLITS}
        check("no molecule is in two splits", len(set().union(*named.values())) == sum(map(len, named.values())))
        check("large is kept apart", named["large"] == {f"{GROUPS[1]}/M5", f"{GROUPS[0]}/M18"})
        check("DNA is divided as published, without the relative", named["nucleic_test"] == {f"{GROUPS[2]}/M{k}" for k in (35, 36)}
              and {n for n in named["train"] if n.startswith("nucleic")} == {f"{GROUPS[2]}/M{k}" for k in (37, 38)})
        check("the relative of a test protein is left out of train", f"{GROUPS[0]}/M2" not in named["train"]
              and len(named["train"]) == 17 + 2 and (part == "left out").sum() == 1 + 1)
        check("val and test are as published", all(named[s] == {n for n, p in published.items() if p == s and not n.startswith("nucleic")} for s in ("val", "test")))

        print("batches")
        seen, sizes, ok = [], [], True
        for b in data.batches("train", 400, torch.Generator().manual_seed(0)):
            seen.append(b["ids"])
            sizes.append(len(b["q"]))
            e = energies(b, b["phi"])
            for k, i in enumerate(b["ids"]):
                alone, m = data.take(i[None]), b["batch"] == k
                ok &= all(torch.equal(b[key][m], alone[key]) for key in data.atoms)
                ok &= abs(float(e[k]) - 0.5 * float((alone["q"] * alone["phi"]).sum())) < 1e-2
        check("a batch holds the right atoms and energies", ok)
        check("an epoch visits every molecule once", torch.equal(torch.cat(seen).sort()[0], data.split["train"]))
        check("batches respect the atom limit", max(sizes) <= 400, f"largest {max(sizes)}")
        check("a molecule above the limit gets its own batch", len(list(data.batches("large", 400))) == 2)

        print("stats on the made-up molecules (only to see that it runs)")
        stats(target, sample=5)
    print(f"\n{sum(results)}/{len(results)} checks passed")
    return all(results)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "prepare" and len(sys.argv) == 3:
        prepare(sys.argv[2])
    elif command == "stats":
        stats(*sys.argv[2:3])
    elif command == "test":
        sys.exit(0 if self_test() else 1)
    else:
        print(__doc__)
