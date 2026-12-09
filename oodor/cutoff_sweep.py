"""How the single-linkage cutoff changes the cluster structure of a dataset.

`splits.py` holds out whole similarity clusters, single linkage, at a fixed cutoff (0.60
on molecules by default). Single linkage chains, and how much depends on how densely the
set is populated, so the same cutoff is not the same rule on a different dataset. This
prints the structure so the cutoff is argued from numbers.

A cutoff is usable when the largest cluster is a small fraction of the set. A cluster
holding a third of the molecules makes one fold into a train/test split.

    oodor cutoff-sweep --dataset gslf
    oodor cutoff-sweep --dataset m2or --axis target --cutoffs 0.4,0.5,0.6
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .datasets import load
from .splits import _clusters, _entity_similarity


def sweep(ds, axis: str, cutoffs) -> pd.DataFrame:
    # One similarity matrix serves every cutoff; it does not depend on where the tree is cut.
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
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--axis", default="molecule", choices=["molecule", "target"])
    ap.add_argument("--cutoffs", default="0.60,0.65,0.70,0.80")
    a = ap.parse_args()

    ds = load(a.dataset)
    cuts = [float(x) for x in a.cutoffs.split(",")]
    out = sweep(ds, a.axis, cuts)
    print(f"\n{ds.name}, {a.axis} axis, single linkage\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
