"""Nearest-neighbour Tanimoto distribution for gslf (GoodScents+Leffingwell) and M2OR.

Question it answers: if you split these molecules at RANDOM, how often does a test
molecule have a near-duplicate sitting in train? That is the leak ODIEU's 5-fold CV
and 80/20 holdout do not control for.

Reports, per dataset:
  - distribution of each molecule's max Tanimoto to ANY other molecule in the set
  - fraction with a neighbour at >= 0.6 (our cutoff), 0.7, 0.8, 0.9
  - single-linkage cluster count at 0.6 and the fraction of molecules in a
    cluster of size >= 2 (those are the ones a random split can leak)
"""
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs import BulkTanimotoSimilarity
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

RDLogger.DisableLog("rdApp.*")
# Importable both as `python -m olfbench.nn_tanimoto` and as a plain script, so the
# package's parent goes on the path rather than one machine's data root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from olfbench.datasets import load  # noqa: E402

GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fps(smiles):
    out, bad = [], 0
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            bad += 1
            continue
        out.append(GEN.GetFingerprint(m))
    return out, bad


def report(name, smiles):
    f, bad = fps(smiles)
    n = len(f)
    print(f"\n=== {name}: {n} parseable molecules ({bad} unparseable) ===", flush=True)
    nn = np.zeros(n)
    rows, cols = [], []
    for i in range(n):
        if i % 1000 == 0:
            print(f"    {i}/{n}", flush=True)
        sims = np.asarray(BulkTanimotoSimilarity(f[i], f))
        sims[i] = -1.0
        nn[i] = sims.max()
        j = np.flatnonzero(sims >= 0.60)
        rows.extend([i] * len(j)); cols.extend(j.tolist())
    print(f"  nearest-neighbour Tanimoto: median {np.median(nn):.3f}  "
          f"mean {nn.mean():.3f}  p10 {np.percentile(nn,10):.3f}  "
          f"p90 {np.percentile(nn,90):.3f}")
    for c in (0.6, 0.7, 0.8, 0.9, 0.95):
        print(f"  fraction with a neighbour >= {c:.2f}: "
              f"{(nn >= c).mean():6.1%}  ({int((nn >= c).sum())} molecules)")
    if rows:
        a = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        k, lab = connected_components(a, directed=False)
    else:
        k, lab = n, np.arange(n)
    sizes = np.bincount(lab)
    inmulti = sizes[lab] >= 2
    print(f"  single-linkage at 0.60: {k} clusters from {n} molecules "
          f"({k/n:.1%} of the molecule count)")
    print(f"  molecules in a cluster of size >= 2: {inmulti.mean():.1%} "
          f"({int(inmulti.sum())}) -- a random molecule split can leak these")
    print(f"  largest cluster: {sizes.max()} molecules")


g = load("gslf")
report("gslf (GoodScents+Leffingwell)", g.molecules.smiles.tolist())
m = load("m2or")
report("M2OR", m.molecules.smiles.tolist())
