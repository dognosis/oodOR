"""Synthetic fixtures. Nothing here touches a real dataset or any file on disk.

A test that needs the real benchmark is a re-run, not a test: slow, and unable to assert
anything the data does not already happen to show. These fixtures are built so the answer
is known before the code runs. We plant a near-duplicate receptor at a known identity
(two of 150 residues differ) and demand that the splitter never separates it from its
twin, which is the leak that holding out by identifier produces.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from oodor.core import Dataset

AA = list("ACDEFGHIKLMNPQRSTVWY")

# Six odorants. The first three are an alcohol series (chemically close), the rest
# are deliberately unlike them and unlike each other.
SMILES = ["CCO", "CCCO", "CCCCO", "c1ccccc1", "Cc1ccccc1", "O=C(C)Oc1ccccc1C(=O)O"]

NEAR_DUP_IDENTITY = 1 - 2 / 150     # 0.9867


def _random_seq(rng, n=150):
    return "".join(rng.choice(AA, size=n))


def _mutate(seq, positions):
    """Change `positions` residues to a different amino acid. Deterministic."""
    s = list(seq)
    for p in positions:
        s[p] = AA[(AA.index(s[p]) + 7) % len(AA)]
    return "".join(s)


def make_receptor_dataset(name="synth", n_targets=6, seed=0) -> Dataset:
    """R0 and R1 are 98.67% identical. R2..R5 are mutually unrelated.

    Labels: y = 1 where (mol_index + target_index) % 3 == 0, which gives every
    receptor exactly 2 actives and 4 inactives -- enough for min_per_class=2 and
    not enough for min_per_class=3, so the same fixture exercises both the
    single-cluster path and the merge path.
    """
    rng = np.random.default_rng(seed)
    base = _random_seq(rng)
    seqs = [base, _mutate(base, [10, 20])]
    seqs += [_random_seq(rng) for _ in range(n_targets - 2)]

    targets = pd.DataFrame({
        "target_id": [f"R{i}" for i in range(n_targets)],
        "kind": "receptor",
        "sequence": seqs,
    })
    molecules = pd.DataFrame({
        "mol_id": [f"M{j}" for j in range(len(SMILES))],
        "smiles": SMILES,
    })
    rows = [
        dict(mol_id=f"M{j}", target_id=f"R{i}", y=int((i + j) % 3 == 0))
        for i in range(n_targets) for j in range(len(SMILES))
    ]
    return Dataset(
        name=name, pairs=pd.DataFrame(rows), molecules=molecules, targets=targets,
        target_kind="receptor", label_origin="binary", citation="synthetic fixture",
    )


def make_percept_dataset(name="synth_percept") -> Dataset:
    """Targets are words. They have no sequence, so target_cold must be UNDEFINED."""
    targets = pd.DataFrame({"target_id": ["fruity", "woody", "minty"], "kind": "percept"})
    molecules = pd.DataFrame({
        "mol_id": [f"M{j}" for j in range(len(SMILES))], "smiles": SMILES,
    })
    rows = [
        dict(mol_id=f"M{j}", target_id=t, y=int((i + j) % 3 == 0))
        for i, t in enumerate(targets.target_id) for j in range(len(SMILES))
    ]
    return Dataset(
        name=name, pairs=pd.DataFrame(rows), molecules=molecules, targets=targets,
        target_kind="percept", label_origin="binary", citation="synthetic fixture",
    )


@pytest.fixture
def ds():
    return make_receptor_dataset()


@pytest.fixture
def percept_ds():
    return make_percept_dataset()


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Point splits.CACHE at a throwaway directory.

    entity_clusters() memoises similarity matrices under a key built from the dataset
    NAME and fingerprint. Without this, a fixture named "synth" would read a matrix a
    previous test wrote, and the suite would pass for the wrong reason.
    """
    import oodor.splits as S
    monkeypatch.setattr(S, "CACHE", tmp_path / "cache")
