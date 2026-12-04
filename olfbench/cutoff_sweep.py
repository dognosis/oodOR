"""How the single-linkage cutoff changes the cluster structure of a dataset.

WHY THIS EXISTS. `splits.py` holds whole similarity clusters out, single linkage, at a
fixed cutoff -- 0.60 on molecules. That rule was chosen on M2OR, where it gives a
largest cluster of 38 of 596 molecules. Single linkage CHAINS, and whether it chains
depends on how densely the set is populated, so the same cutoff is not the same rule
on a different dataset. This prints the structure so the choice is argued from numbers
rather than asserted.

Read the output as: a cutoff is usable when the largest cluster is a small fraction of
the set. A cluster holding a third of the molecules is one fold that is really a
train/test split, and 1,500 folds that are each a handful of molecules.

    python -m olfbench.cutoff_sweep --dataset gslf
    python -m olfbench.cutoff_sweep --dataset m2or --axis target --cutoffs 0.4,0.5,0.6
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import datasets  # noqa: F401  (registers the adapters)
from .core import DATASETS
from .splits import _clusters, _entity_similarity


def sweep(ds, axis: str, cutoffs) -> pd.DataFrame:
    # One similarity matrix, reused at every cutoff: the matrix is the expensive part
    # and it does not depend on where the tree is cut.
    sim, idx = _entity_similarity(ds, axis)
    n = len(idx)
    rows = []
    for c in cutoffs:
        lab = _clusters(sim, c)
        sizes = np.bincount(lab)
        rows.append(dict(cutoff=c, n_entities=n, clusters=int(lab.max()),
                         largest=int(sizes.max()),
                         pct_of_set=round(100.0 * sizes.max() / n, 1),
                         singletons=int((sizes == 1).sum())))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--axis", default="molecule", choices=["molecule", "target"])
    ap.add_argument("--cutoffs", default="0.60,0.65,0.70,0.80")
    a = ap.parse_args()

    ds = DATASETS[a.dataset]()
    cuts = [float(x) for x in a.cutoffs.split(",")]
    out = sweep(ds, a.axis, cuts)
    print(f"\n{ds.name}, {a.axis} axis, single linkage\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
