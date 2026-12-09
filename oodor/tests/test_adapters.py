"""The dataset adapters, on tiny files in the same format as the real sources.

These pin the column names and conventions each adapter depends on. They cannot say
whether a real download matches: the dataset fingerprint in the frozen splits does that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from oodor import datasets, paths
from oodor.tests.conftest import SMILES


@pytest.fixture
def m2or_files(tmp_path, monkeypatch):
    rows = []
    for j, smi in enumerate(SMILES):
        for i in range(3):
            rows.append(dict(
                mol_id=100 + j, seq_id=f"S{i}", canonicalSMILES=smi,
                mutated_Sequence="ACDEFGHIKL" * (i + 1),
                _DataQuality=["ec50", "primaryScreening", "secondaryScreening"][i],
                Responsive=int((i + j) % 3 == 0)))
    pairs = tmp_path / "pairs.csv"
    pd.DataFrame(rows).to_csv(pairs, sep=";", index=False)
    ann = tmp_path / "ann.csv"
    pd.DataFrame(dict(seq_id=["S0", "S1", "S2"], gene_id=[1, 2, 3],
                      Mutation=[None, "A12V", None])).to_csv(ann, sep=";", index=False)
    monkeypatch.setattr(paths, "M2OR_PAIRS", pairs)
    monkeypatch.setattr(paths, "M2OR_ANNOTATIONS", ann)


def test_m2or_adapter_builds_the_common_form(m2or_files):
    ds = datasets.load("m2or")
    assert ds.target_kind == "receptor" and ds.supports_target_cold
    assert len(ds.pairs) == 3 * len(SMILES)
    assert set(ds.pairs.columns) >= {"mol_id", "target_id", "y", "tier"}
    assert set(ds.pairs.mol_id) == {str(100 + j) for j in range(len(SMILES))}
    assert set(ds.targets.sequence) == {"ACDEFGHIKL" * k for k in (1, 2, 3)}
    assert ds.fingerprint().startswith("v2-")


def test_m2or_tier_filter_and_mutant_filter(m2or_files):
    assert set(datasets.load("m2or", tier="ec50").pairs.tier) == {"ec50"}
    both = datasets.load("m2or", tier="ec50,primaryScreening")
    assert set(both.pairs.tier) == {"ec50", "primaryScreening"}
    no_mutants = datasets.load("m2or", drop_mutants=True)
    assert "S1" not in set(no_mutants.pairs.target_id)


@pytest.fixture
def gslf_file(tmp_path, monkeypatch):
    n = 40
    rng = np.random.default_rng(0)
    smiles = [f"C{'C' * k}O" for k in range(n)]
    df = pd.DataFrame(dict(IsomericSMILES=smiles, CID=np.arange(n) + 1000,
                           MolecularWeight=rng.uniform(40, 300, n)))
    df["fruity"] = rng.integers(0, 2, n).astype(float)
    df["rare"] = 0.0
    df.loc[:2, "rare"] = 1.0                       # 3 positives: below min_positives
    df["woody"] = rng.integers(0, 2, n).astype(float)
    df.loc[:9, "woody"] = np.nan                   # unannotated, must be dropped
    f = tmp_path / "gslf.csv"
    df.to_csv(f, index=False)
    monkeypatch.setattr(paths, "GSLF", f)


def test_gslf_keeps_descriptors_by_structure_and_drops_blanks(gslf_file):
    ds = datasets.load("gslf", min_positives=5)
    descriptors = set(ds.targets.target_id)
    assert descriptors == {"fruity", "woody"}, (
        "CID and MolecularWeight are numeric but not 0/1, and 'rare' is below "
        f"min_positives; got {descriptors}")
    woody = ds.pairs[ds.pairs.target_id == "woody"]
    assert len(woody) == 30, "unannotated cells must be dropped, not coded as negatives"
    assert not ds.supports_target_cold


@pytest.fixture
def openpom_file(tmp_path, monkeypatch):
    df = pd.DataFrame(dict(nonStereoSMILES=["CCO", "CCCO", "c1ccccc1"],
                           descriptors=["a;b", "a", "b"], fruity=[1, 0, 0], woody=[0, 0, 1]))
    f = tmp_path / "openpom.csv"
    df.to_csv(f, index=False)
    monkeypatch.setattr(paths, "GSLF_OPENPOM", f)


def test_openpom_adapter_reads_every_label_column(openpom_file):
    ds = datasets.load("gslf_openpom")
    assert set(ds.targets.target_id) == {"fruity", "woody"}
    assert len(ds.pairs) == 6
    assert ds.pairs.y.sum() == 2


def test_unwritten_adapters_say_what_they_will_read():
    with pytest.raises(NotImplementedError, match="Carey"):
        datasets.load("carey")


def test_unknown_dataset_lists_the_known_ones():
    with pytest.raises(KeyError, match="m2or"):
        datasets.load("nope")
