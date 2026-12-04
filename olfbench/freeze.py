"""Write fold membership to disk so a published number names a reproducible split.

WHY ENTITY IDS AND NOT PAIR INDICES. A fold could be frozen as the row numbers it
holds out, but those are meaningless to anyone who assembles the pair table in a
different order, and they say nothing about what the fold asks. A cold fold is
*defined* by which molecules or receptors are unseen, so that is what is stored:
mol_id / target_id lists. Anyone with the source data reconstructs the fold without
rerunning the clustering, without edlib, and without reproducing our RNG. The
clustering becomes an implementation detail of how the split was DESIGNED rather
than something a user must re-execute to USE it.

WHY CHECKSUMS TOO. Entity lists are the definition; the index arrays are what gets
scored. A sha256 over each fold's sorted train and test indices turns "I think I
rebuilt your split" into a check that either passes or fails. load_frozen() verifies
them and refuses to hand back a fold that does not match.

THE RANDOM CELL IS DIFFERENT. It is not entity-defined -- it is an arbitrary
partition of pairs -- so its test row indices are stored directly. That is honest
about what that cell is, and it is the reason the random cell cannot be ported to a
differently-ordered copy of the data while the cold cells can.

    python -m olfbench.freeze --dataset m2or --out olfbench/splits_frozen
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import splits
from .core import Dataset, Fold
from .datasets import load

VERSION = "v1"


def _commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, cwd=Path(__file__).parent).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _sha(idx: np.ndarray) -> str:
    return hashlib.sha256(np.sort(np.asarray(idx, dtype=np.int64)).tobytes()).hexdigest()[:16]


def _held(ds: Dataset, fold: Fold, col: str) -> list[str]:
    """Entities ABSENT FROM TRAIN -- which is the fold's actual definition.

    Not "present in test". In both_cold a pair touching a held molecule OR a held
    target, but not both, lands in neither train nor test: test is the intersection,
    train is the pairs touching neither. So an entity can be genuinely held out and
    never appear in the test set at all. Defining held = (everything - train) catches
    those; defining it from the test side silently drops them and the rebuilt train
    set comes out too large. The checksum caught exactly that.

    For molecule_cold and target_cold train and test partition the pairs, so the two
    definitions agree and this changes nothing."""
    tr = ds.pairs.iloc[fold.train]
    return sorted(set(ds.pairs[col].astype(str)) - set(tr[col].astype(str)))


def _both_cold_held(ds: Dataset, fold: Fold):
    """The held entity sets for a both_cold draw, recovered from its recorded seed.

    These cannot be read off the fold's index arrays. both_cold holds out a FRACTION
    of clusters on each axis and tests on the intersection, so a pair touching a held
    molecule or a held target but not both is in neither train nor test. Reading the
    held set from the test side misses entities whose pairs all fell in that gap;
    reading it from the train side wrongly includes entities that are not held but
    happen to have every pair touching a held target. Only cluster membership is the
    truth, and only the splitter knows it -- so it is reproduced here, ONCE, at freeze
    time. Consumers never rerun this: they get the expanded id lists.
    """
    m = fold.meta
    mc = pd.Series(splits.entity_clusters(ds, "molecule", m["mol_cutoff"]))
    tc = pd.Series(splits.entity_clusters(ds, "target", m["seq_cutoff"]))
    mols = np.unique(ds.pairs.mol_id.map(mc).to_numpy())
    tgts = np.unique(ds.pairs.target_id.map(tc).to_numpy())
    rng = np.random.default_rng(m["seed"])
    frac = m["frac_held"]
    hm = set(rng.choice(mols, max(1, int(len(mols) * frac)), replace=False).tolist())
    ht = set(rng.choice(tgts, max(1, int(len(tgts) * frac)), replace=False).tolist())
    return (sorted(mc[mc.isin(hm)].index.astype(str)),
            sorted(tc[tc.isin(ht)].index.astype(str)))


def freeze_cell(ds: Dataset, cell: str, **kw) -> dict:
    folds = splits.build(ds, cell, **kw)
    out = []
    for f in folds:
        rec = dict(fold_id=f.fold_id, cell=f.cell, meta=f.meta,
                   n_train=int(len(f.train)), n_test=int(len(f.test)),
                   n_test_actives=int(ds.pairs.iloc[f.test].y.sum()),
                   sha_train=_sha(f.train), sha_test=_sha(f.test))
        if cell == "random":
            rec["test_indices"] = [int(i) for i in np.sort(f.test)]
        elif cell == "molecule_cold":
            rec["held_mol_ids"] = _held(ds, f, "mol_id")
        elif cell == "target_cold":
            rec["held_target_ids"] = _held(ds, f, "target_id")
        elif cell == "both_cold":
            hm, ht = _both_cold_held(ds, f)
            rec["held_mol_ids"], rec["held_target_ids"] = hm, ht
        out.append(rec)
    return dict(cell=cell, n_folds=len(out), folds=out)


def rebuild(ds: Dataset, rec: dict) -> Fold:
    """Reconstruct one fold from its frozen record, then verify it against the
    checksums. A mismatch raises: a split that silently differs from the published
    one is worse than no frozen split at all."""
    p = ds.pairs
    cell = rec["cell"]
    if cell == "random":
        test = np.asarray(rec["test_indices"], dtype=np.int64)
        train = np.setdiff1d(np.arange(len(p), dtype=np.int64), test)
    elif cell in ("molecule_cold", "target_cold"):
        col = "mol_id" if cell == "molecule_cold" else "target_id"
        key = "held_mol_ids" if cell == "molecule_cold" else "held_target_ids"
        mask = p[col].astype(str).isin(set(rec[key])).to_numpy()
        test, train = np.flatnonzero(mask), np.flatnonzero(~mask)
    elif cell == "both_cold":
        hm = p.mol_id.astype(str).isin(set(rec["held_mol_ids"])).to_numpy()
        ht = p.target_id.astype(str).isin(set(rec["held_target_ids"])).to_numpy()
        test, train = np.flatnonzero(hm & ht), np.flatnonzero(~hm & ~ht)
    else:
        raise KeyError(cell)
    for name, got, want in (("test", _sha(test), rec["sha_test"]),
                            ("train", _sha(train), rec["sha_train"])):
        if got != want:
            raise ValueError(
                f"{rec['fold_id']}: rebuilt {name} does not match the frozen split "
                f"({got} != {want}). The dataset is not the one this split was cut "
                f"from, or the adapter changed.")
    return Fold(train, test, cell, rec["fold_id"], dict(rec.get("meta", {})))


def load_frozen(ds: Dataset, path, cell: str) -> list[Fold]:
    d = json.loads((Path(path) / f"{cell}.json").read_text())
    man = json.loads((Path(path) / "manifest.json").read_text())
    if man["dataset_fingerprint"] != ds.fingerprint():
        raise ValueError(
            f"fingerprint mismatch: splits were cut from {man['dataset_fingerprint']}, "
            f"this Dataset is {ds.fingerprint()}. Refusing to pretend they are the same.")
    return [rebuild(ds, r) for r in d["folds"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="m2or")
    ap.add_argument("--out", default=str(Path(__file__).parent / "splits_frozen"))
    ap.add_argument("--cutoff", type=float, default=0.60)
    a = ap.parse_args()

    ds = load(a.dataset)
    out = Path(a.out) / f"{a.dataset}_{VERSION}"
    out.mkdir(parents=True, exist_ok=True)
    cells = ["random", "molecule_cold"]
    if ds.supports_target_cold:
        cells += ["target_cold", "both_cold"]

    man = dict(version=VERSION, dataset=ds.name, dataset_fingerprint=ds.fingerprint(),
               n_pairs=int(ds.n_pairs), n_molecules=int(ds.pairs.mol_id.nunique()),
               n_targets=int(ds.pairs.target_id.nunique()),
               active_rate=round(ds.active_rate, 6), label_policy=ds.label_policy,
               target_kind=ds.target_kind, mol_cutoff=a.cutoff, seq_cutoff=a.cutoff,
               linkage="single", min_per_class=5, merge_small=True,
               git_commit=_commit(), created=time.strftime("%Y-%m-%dT%H:%M:%S"),
               cells={}, undefined_cells={})
    if not ds.supports_target_cold:
        man["undefined_cells"] = {c: f"targets are {ds.target_kind}s with no representation"
                                  for c in ("target_cold", "both_cold")}

    for cell in cells:
        print(f"\n=== {cell} ===")
        d = freeze_cell(ds, cell, cutoff=a.cutoff)
        (out / f"{cell}.json").write_text(json.dumps(d, indent=1))
        man["cells"][cell] = d["n_folds"]
        print(f"  froze {d['n_folds']} folds -> {out / (cell + '.json')}")

    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"\nwrote manifest -> {out / 'manifest.json'}")

    print("\n=== verifying every fold rebuilds from its frozen record ===")
    bad = 0
    for cell in cells:
        folds = load_frozen(ds, out, cell)
        print(f"  {cell:<15} {len(folds)} folds rebuilt and checksum-verified")
    print("OK" if bad == 0 else f"{bad} FAILED")


if __name__ == "__main__":
    main()
