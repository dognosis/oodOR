"""Core types and registries.

Every dataset in this field is a sparse matrix of (molecule x target) -> response. Only
the meaning of a target changes:

    dataset            target_kind   a target is...
    M2OR, M2iOR        receptor      an OR amino-acid sequence
    Hallem, Carey      osn           an empty-neuron recording of one OR
    Mainland           receptor      an OR sequence (luciferase readout)
    GoodScents/Leff.   percept       a word ("fruity", "woody")

Putting all of them in one `Dataset` lets one split implementation and one set of models
serve every dataset. It also makes the limits explicit: a `percept` target has no
sequence, so a target-cold split over it is undefined and raises (see splits.py).

Registries are plain dicts, populated when the package is imported.
"""
from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

FINGERPRINT_VERSION = 2       # bump whenever the hash INPUT changes, never the format
TARGET_KINDS = ("receptor", "osn", "percept")
LABEL_ORIGINS = ("binary", "continuous")


def source_commit() -> str:
    """Short commit hash of the checkout this package runs from, or "unknown"."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, cwd=Path(__file__).parent)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


@dataclass
class Dataset:
    """One olfaction dataset in the common (molecule x target) form.

    pairs      : mol_id, target_id, y (int 0/1), and optionally
                 value (the original continuous reading) and tier (label quality)
    molecules  : mol_id, smiles
    targets    : target_id, kind, and optionally sequence
    """

    name: str
    pairs: pd.DataFrame
    molecules: pd.DataFrame
    targets: pd.DataFrame
    target_kind: str
    label_origin: str
    citation: str
    label_policy: str = "native_binary"
    notes: str = ""

    def __post_init__(self):
        if self.target_kind not in TARGET_KINDS:
            raise ValueError(f"{self.name}: target_kind {self.target_kind!r} not in {TARGET_KINDS}")
        if self.label_origin not in LABEL_ORIGINS:
            raise ValueError(f"{self.name}: label_origin {self.label_origin!r}")
        for col in ("mol_id", "target_id", "y"):
            if col not in self.pairs.columns:
                raise ValueError(f"{self.name}: pairs is missing column {col!r}")
        if not set(np.unique(self.pairs.y)) <= {0, 1}:
            raise ValueError(f"{self.name}: y must be 0/1 after the label policy is applied")
        missing_mol = set(self.pairs.mol_id) - set(self.molecules.mol_id)
        missing_tgt = set(self.pairs.target_id) - set(self.targets.target_id)
        if missing_mol:
            raise ValueError(f"{self.name}: {len(missing_mol)} mol_id in pairs absent from molecules")
        if missing_tgt:
            raise ValueError(f"{self.name}: {len(missing_tgt)} target_id in pairs absent from targets")
        if self.target_kind != "percept" and "sequence" not in self.targets.columns:
            raise ValueError(f"{self.name}: target_kind {self.target_kind!r} requires a sequence column")
        self.pairs = self.pairs.reset_index(drop=True)

    # -- descriptive -------------------------------------------------------
    @property
    def n_pairs(self) -> int:
        return len(self.pairs)

    @property
    def active_rate(self) -> float:
        return float(self.pairs.y.mean())

    @property
    def supports_target_cold(self) -> bool:
        """False for perceptual sets: an unseen descriptor has no representation."""
        return self.target_kind in ("receptor", "osn")

    def fingerprint(self) -> str:
        """Content hash of what is scored, stored in every result row.

        Covers the pair ids and labels, and the SMILES and sequences of every entity a
        pair references, so correcting a structure changes the fingerprint. Entities no
        pair uses are ignored, and the hash does not depend on row order.

        The "v2-" prefix names the hashing scheme (v1 hashed ids and labels only), so a
        v1 and a v2 fingerprint are never mistaken for each other. A hyphen, not a
        colon, because the string is used in cache file names.
        """
        h = hashlib.sha256()
        for col in ("mol_id", "target_id", "y"):
            h.update(pd.util.hash_pandas_object(self.pairs[col], index=False).values.tobytes())

        if "smiles" in self.molecules.columns:
            used = set(self.pairs.mol_id)
            mols = self.molecules.drop_duplicates("mol_id")
            mols = mols[mols.mol_id.isin(used)].sort_values("mol_id")
            for s in mols.smiles.astype(str):
                h.update(s.encode("utf-8"))
                h.update(b"\x00")          # separator: "AB"+"C" must not hash as "A"+"BC"

        if "sequence" in self.targets.columns:
            used = set(self.pairs.target_id)
            tgts = self.targets.drop_duplicates("target_id")
            tgts = tgts[tgts.target_id.isin(used)].sort_values("target_id")
            for s in tgts.sequence.astype(str):
                h.update(s.encode("utf-8"))
                h.update(b"\x00")

        return f"v{FINGERPRINT_VERSION}-{h.hexdigest()[:16]}"

    def summary(self) -> dict:
        return dict(
            dataset=self.name, target_kind=self.target_kind, label_origin=self.label_origin,
            label_policy=self.label_policy, n_pairs=self.n_pairs,
            n_molecules=int(self.pairs.mol_id.nunique()),
            n_targets=int(self.pairs.target_id.nunique()),
            active_rate=round(self.active_rate, 4),
            supports_target_cold=self.supports_target_cold,
            fingerprint=self.fingerprint(), citation=self.citation,
        )

    def __repr__(self):
        return (f"<Dataset {self.name} {self.n_pairs} pairs, "
                f"{self.pairs.mol_id.nunique()} mol x {self.pairs.target_id.nunique()} "
                f"{self.target_kind}, active {self.active_rate:.3f}>")


@dataclass
class Fold:
    """One train/test division. `train` and `test` index into Dataset.pairs."""

    train: np.ndarray
    test: np.ndarray
    cell: str                       # random | molecule_cold | target_cold | both_cold
    fold_id: str
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.train = np.asarray(self.train, dtype=np.int64)
        self.test = np.asarray(self.test, dtype=np.int64)
        overlap = np.intersect1d(self.train, self.test)
        if overlap.size:
            raise ValueError(f"fold {self.fold_id}: {overlap.size} pairs in both train and test")

    def describe(self, ds: Dataset) -> dict:
        tr, te = ds.pairs.iloc[self.train], ds.pairs.iloc[self.test]
        return dict(
            cell=self.cell, fold_id=self.fold_id,
            n_train=len(tr), n_test=len(te), n_test_actives=int(te.y.sum()),
            n_test_targets=int(te.target_id.nunique()),
            n_test_molecules=int(te.mol_id.nunique()),
            frac_test_mols_unseen=float((~te.mol_id.isin(tr.mol_id)).mean()),
            frac_test_targets_unseen=float((~te.target_id.isin(tr.target_id)).mean()),
            **self.meta,
        )


class Model:
    """A benchmark arm: anything from a lookup table to a neural network.

    `fit` receives one fold's training pairs and the Dataset (for features) and must not
    look at test pairs. `predict` returns one score per test pair, higher meaning more
    likely active.

    `ctx` carries fold metadata, including the cluster of every entity. Control arms use
    it: a random-tag control draws one tag per cluster, not per entity, so it has the
    same resolution as a real encoding and the comparison is not rigged.
    """

    name = "unnamed"
    # What the arm needs from the target side, which decides where it is defined:
    #   None       nothing: molecule features only
    #   "identity" a tag per target; needs only that the target was seen in training,
    #              so it is defined wherever a target has an id, words included
    #   "sequence" a residue-derived encoding; undefined for words
    target_feature_source = None
    kind = "classical"                    # classical | lookup | deep

    def fit(self, ds: Dataset, train: pd.DataFrame, ctx: dict) -> "Model":
        raise NotImplementedError

    def predict(self, ds: Dataset, test: pd.DataFrame, ctx: dict) -> np.ndarray:
        raise NotImplementedError


DATASETS: dict[str, Callable[..., Dataset]] = {}
SPLITS: dict[str, Callable[..., list]] = {}
MODELS: dict[str, Callable[..., Model]] = {}


def dataset(name):
    def deco(fn):
        DATASETS[name] = fn
        return fn
    return deco


def split(name):
    def deco(fn):
        SPLITS[name] = fn
        return fn
    return deco


def model(name):
    def deco(cls):
        MODELS[name] = cls
        cls.name = name
        return cls
    return deco
