"""Training data: PB reaction potentials of small proteins for many charge sets.

    python dataset.py list                 choose structures from the Protein Data Bank
    python dataset.py download             fetch every chosen structure (safe to rerun)
    python dataset.py make [n_structures]  download, prepare and solve (safe to rerun)

One file per structure, data/samples/<id>.npz, with
    x (N,3), radii (N), elements (N), q (n_sets, N), phi (n_sets, N), split
phi is the reaction potential at the atoms (e/angstrom) due to the charges q.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import subprocess
import sys
import time
import urllib.request
import zlib
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np

import molecules
import poisson

ROOT = Path("data")
IDS, PDB, PQR, SAMPLES = ROOT / "ids.json", ROOT / "pdb", ROOT / "pqr", ROOT / "samples"
SETTINGS = dict(eps_in=1.0, eps_out=80.0, h=0.5, pad=6.0, probe=1.4)
N_SETS = 8  # the molecule's own charges, then random ones


def search_structures():
    """One representative per 30%-identity group of single-protein entries, 15-45 residues."""
    def term(attribute, operator, value):
        return {"type": "terminal", "service": "text",
                "parameters": {"attribute": attribute, "operator": operator, "value": value}}

    query = {
        "query": {"type": "group", "logical_operator": "and", "nodes": [
            term("entity_poly.rcsb_entity_polymer_type", "exact_match", "Protein"),
            term("rcsb_entry_info.polymer_entity_count_protein", "equals", 1),
            term("rcsb_entry_info.polymer_entity_count_nucleic_acid", "equals", 0),
            term("rcsb_entry_info.deposited_polymer_monomer_count", "range",
                 {"from": 15, "to": 45, "include_lower": True, "include_upper": True}),
        ]},
        "return_type": "polymer_entity",
        "request_options": {
            "paginate": {"start": 0, "rows": 5000},
            "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": 30},
            "group_by_return_type": "representatives",
        },
    }
    request = urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query",
                                     data=json.dumps(query).encode(), headers={"Content-Type": "application/json"})
    result = json.load(urllib.request.urlopen(request, timeout=120))
    ids = sorted({r["identifier"].split("_")[0] for r in result["result_set"]})
    ROOT.mkdir(exist_ok=True)
    IDS.write_text(json.dumps(ids))
    print(f"{len(ids)} structures")


def first_chain(text):
    """Protein atoms of the first chain of the first model. None if the chain is broken."""
    lines, chain = [], None
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM") or line[16] not in " A":
            continue
        chain = line[21] if chain is None else chain
        if line[21] == chain:
            lines.append(line[:16] + " " + line[17:])
    previous_c = None
    for line in lines:
        name, xyz = line[12:16].strip(), np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        if name == "N" and previous_c is not None and np.linalg.norm(xyz - previous_c) > 2.0:
            return None
        if name == "C":
            previous_c = xyz
    return "\n".join(lines) + "\n" if lines else None


def fetch(name):
    path = PDB / f"{name}.pdb"
    if path.exists():
        return name, True
    for attempt in range(3):
        try:
            data = urllib.request.urlopen(f"https://files.rcsb.org/download/{name}.pdb", timeout=60).read()
            path.with_suffix(".partial").write_bytes(data)
            path.with_suffix(".partial").rename(path)
            return name, True
        except Exception:
            time.sleep(2 * (attempt + 1))
    return name, False


def download():
    PDB.mkdir(parents=True, exist_ok=True)
    ids = json.loads(IDS.read_text())
    failed = []
    with ThreadPool(8) as pool:
        for k, (name, ok) in enumerate(pool.imap_unordered(fetch, ids), 1):
            if not ok:
                failed.append(name)
            if k % 200 == 0 or k == len(ids):
                print(f"{k}/{len(ids)} fetched, {len(failed)} failed", flush=True)
    if failed:
        print("failed:", " ".join(failed))


def prepare(name):
    """Give one downloaded entry hydrogens, charges and radii. Returns the pqr path."""
    pqr = PQR / f"{name}.pqr"
    if pqr.exists():
        return pqr
    text = first_chain((PDB / f"{name}.pdb").read_text())
    if text is None:
        raise ValueError("no protein chain, or a broken one")
    clean = PDB / f"{name}_chain.pdb"
    clean.write_text(text)
    partial = PQR / f"{name}.partial"
    subprocess.run(["pdb2pqr", "--ff=AMBER", "--keep-chain", str(clean), str(partial)],
                   check=True, capture_output=True, timeout=300)
    partial.rename(pqr)
    return pqr


def charge_sets(q, rng):
    """The real charges, then random ones: half dense, half a few point charges.

    Sparse sets probe individual pair interactions; dense ones resemble real use.
    """
    sets = [q]
    for k in range(1, N_SETS):
        random = rng.standard_normal(len(q)) * q.std()
        if k % 2:
            few = rng.choice(len(q), rng.integers(1, 9), replace=False)
            random = np.zeros(len(q))
            random[few] = rng.choice([-1.0, 1.0], len(few))
        sets.append(random)
    return np.array(sets)


def split_of(name):
    """Fixed by the name alone: 80% train, 10% validation, 10% test."""
    k = zlib.crc32(name.encode()) % 10
    return "test" if k == 0 else "val" if k == 1 else "train"


def make_one(name):
    out = SAMPLES / f"{name}.npz"
    if out.exists():
        return name, "done", 0
    try:
        x, q, radii, elements = molecules.load(prepare(name))
        if len(q) > 900:
            raise ValueError("too large")
        if abs(q.sum() - round(q.sum())) > 0.05:
            raise ValueError("total charge is not an integer: atoms are probably missing")
        sets = charge_sets(q, np.random.default_rng(zlib.crc32(name.encode())))
        molecule = poisson.Molecule(x, radii, **SETTINGS)
        phi = np.array([molecule.reaction_potential(s) for s in sets])
        partial = SAMPLES / f"{name}.partial.npz"
        np.savez_compressed(partial, x=x, radii=radii, elements=elements, q=sets.astype(np.float32),
                            phi=phi.astype(np.float32), split=split_of(name))
        partial.rename(out)
        return name, "made", len(q)
    except Exception as error:
        return name, f"skipped: {type(error).__name__}: {str(error)[:80]}", 0


def _single_thread():
    poisson.FFT_THREADS = 1


def make(n_structures, processes=max(1, (os.cpu_count() or 8) - 2)):
    for folder in (PDB, PQR, SAMPLES):
        folder.mkdir(parents=True, exist_ok=True)
    (ROOT / "settings.json").write_text(json.dumps({**SETTINGS, "n_sets": N_SETS}, indent=2))
    ids = json.loads(IDS.read_text())
    np.random.default_rng(0).shuffle(ids)
    start, made, skipped = time.time(), 0, 0
    with Pool(processes, initializer=_single_thread) as pool:
        for k, (name, status, atoms) in enumerate(pool.imap_unordered(make_one, ids[:n_structures]), 1):
            made += status == "made"
            if status.startswith("skipped"):
                skipped += 1
                print(f"  {name} {status}", flush=True)
            if k % 20 == 0 or k == min(n_structures, len(ids)):
                print(f"{k}/{min(n_structures, len(ids))}: {made} made, {skipped} skipped, "
                      f"{(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        search_structures()
    elif sys.argv[1] == "download":
        download()
    else:
        make(int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
