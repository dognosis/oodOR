"""Nearest-neighbour Tanimoto structure of a molecule set.

If molecules are split at random, how often does a test molecule have a near-duplicate
in train? For each dataset this reports the distribution of every molecule's maximum
Tanimoto to any other molecule, the fraction with a neighbour at 0.6-0.95, and the
single-linkage cluster structure at 0.6.

    oodor neighbours --dataset gslf --dataset m2or
"""
from __future__ import annotations

import argparse

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs import BulkTanimotoSimilarity
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .datasets import load

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fingerprints(smiles):
    """Fingerprints of the parseable SMILES, and the number that failed to parse."""
    out, bad = [], 0
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None:
            bad += 1
            continue
        out.append(GEN.GetFingerprint(mol))
    return out, bad


def report(name, smiles):
    fps, bad = fingerprints(smiles)
    n = len(fps)
    print(f"\n=== {name}: {n} parseable molecules ({bad} unparseable) ===", flush=True)
    nearest = np.zeros(n)
    rows, cols = [], []
    for i in range(n):
        if i % 1000 == 0:
            print(f"    {i}/{n}", flush=True)
        sims = np.asarray(BulkTanimotoSimilarity(fps[i], fps))
        sims[i] = -1.0
        nearest[i] = sims.max()
        j = np.flatnonzero(sims >= 0.60)
        rows.extend([i] * len(j))
        cols.extend(j.tolist())
    print(f"  nearest-neighbour Tanimoto: median {np.median(nearest):.3f}  "
          f"mean {nearest.mean():.3f}  p10 {np.percentile(nearest, 10):.3f}  "
          f"p90 {np.percentile(nearest, 90):.3f}")
    for c in (0.6, 0.7, 0.8, 0.9, 0.95):
        print(f"  fraction with a neighbour >= {c:.2f}: "
              f"{(nearest >= c).mean():6.1%}  ({int((nearest >= c).sum())} molecules)")
    if rows:
        adjacency = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        n_clusters, labels = connected_components(adjacency, directed=False)
    else:
        n_clusters, labels = n, np.arange(n)
    sizes = np.bincount(labels)
    in_cluster = sizes[labels] >= 2
    print(f"  single linkage at 0.60: {n_clusters} clusters from {n} molecules "
          f"({n_clusters / n:.1%} of the molecule count)")
    print(f"  molecules in a cluster of size >= 2: {in_cluster.mean():.1%} "
          f"({int(in_cluster.sum())}); a random molecule split can leak these")
    print(f"  largest cluster: {sizes.max()} molecules")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", default=None,
                    help="dataset name; repeat for several (default: gslf and m2or)")
    args = ap.parse_args()
    for name in args.dataset or ["gslf", "m2or"]:
        ds = load(name)
        report(ds.name, ds.molecules.smiles.tolist())


if __name__ == "__main__":
    main()
