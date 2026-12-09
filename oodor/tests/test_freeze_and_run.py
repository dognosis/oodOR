"""Frozen splits, the runner that consumes them, and the featuriser they depend on."""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from oodor import features, freeze, paths, splits
from oodor.run import run as run_arms
from oodor.tests.conftest import SMILES, make_receptor_dataset

needs_edlib = pytest.mark.skipif(
    importlib.util.find_spec("edlib") is None, reason="sequence identity needs edlib")
needs_rdkit = pytest.mark.skipif(
    importlib.util.find_spec("rdkit") is None, reason="ECFP needs rdkit")


def _write_frozen(ds, directory, cells=("random", "target_cold")):
    manifest = dict(version=freeze.VERSION, dataset_fingerprint=ds.fingerprint(), cells={})
    for cell in cells:
        kw = dict(min_per_class=2) if cell != "random" else {}
        record = freeze.freeze_cell(ds, cell, **kw)
        (directory / f"{cell}.json").write_text(json.dumps(record))
        manifest["cells"][cell] = record["n_folds"]
    (directory / "manifest.json").write_text(json.dumps(manifest))


@needs_edlib
def test_frozen_folds_rebuild_exactly(ds, tmp_path):
    _write_frozen(ds, tmp_path)
    for cell, kw in (("random", {}), ("target_cold", dict(min_per_class=2))):
        built = splits.build(ds, cell, **kw)
        rebuilt = freeze.load_frozen(ds, tmp_path, cell)
        assert [f.fold_id for f in rebuilt] == [f.fold_id for f in built]
        for a, b in zip(built, rebuilt):
            assert np.array_equal(np.sort(a.train), np.sort(b.train))
            assert np.array_equal(np.sort(a.test), np.sort(b.test))


@needs_edlib
def test_frozen_splits_refuse_a_different_dataset(ds, tmp_path):
    _write_frozen(ds, tmp_path, cells=("target_cold",))
    changed = make_receptor_dataset()
    changed.molecules.loc[0, "smiles"] = "CCCCCO"      # one corrected structure
    assert changed.fingerprint() != ds.fingerprint()
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        freeze.load_frozen(changed, tmp_path, "target_cold")


@needs_edlib
def test_a_tampered_checksum_is_refused(ds, tmp_path):
    _write_frozen(ds, tmp_path, cells=("target_cold",))
    path = tmp_path / "target_cold.json"
    record = json.loads(path.read_text())
    record["folds"][0]["sha_test"] = "0" * 16
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="does not match the frozen split"):
        freeze.load_frozen(ds, tmp_path, "target_cold")


@needs_edlib
@needs_rdkit
def test_run_scores_every_arm_on_frozen_folds(ds, tmp_path):
    _write_frozen(ds, tmp_path, cells=("target_cold",))
    res = run_arms(ds, "target_cold", ["molecule_marginal", "target_marginal"],
                     frozen=tmp_path)
    frozen_ids = {f.fold_id for f in freeze.load_frozen(ds, tmp_path, "target_cold")}
    assert set(res.fold_id) == frozen_ids
    assert (res.status == "ok").all()
    assert (res.n_violations_target == 0).all()


def test_missing_frozen_splits_say_how_to_create_them():
    with pytest.raises(FileNotFoundError, match="oodor freeze"):
        freeze.frozen_dir("no_such_dataset")


def test_a_missing_source_file_says_where_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="docs/DATA.md"):
        paths.require(tmp_path / "absent.csv")


@needs_rdkit
def test_ecfp_matches_the_legacy_rdkit_call():
    """The shipped frozen splits were built with AllChem.GetMorganFingerprintAsBitVect.
    The generator API must produce the same bits, or cached similarities and clusters
    would silently change."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    new = features.ecfp(SMILES)
    for row, smi in zip(new, SMILES):
        bits = np.zeros((2048,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(
            AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048),
            bits)
        assert np.array_equal(row, bits), smi


@needs_rdkit
def test_unparseable_smiles_give_a_zero_row_not_an_error():
    out = features.ecfp(["CCO", "not a smiles"])
    assert out[0].sum() > 0
    assert out[1].sum() == 0
    assert np.isnan(features.physchem(["not a smiles"])).all()


def test_grid_summary_never_pools_cells(ds):
    import pandas as pd
    from oodor.run import summarise_cells

    rows = []
    for cell, auc_floor, auc_arm in (("random", 0.5, 0.9), ("target_cold", 0.7, 0.6)):
        for k in range(3):
            for model, auc in (("molecule_marginal", auc_floor), ("ecfp_hgb", auc_arm)):
                rows.append(dict(status="ok", cell=cell, fold_id=f"{cell}_{k}", model=model,
                                 pooled_auc=auc, within_target_auc=auc, auprc=auc,
                                 fit_seconds=0.0))
    out = summarise_cells(pd.DataFrame(rows)).set_index(["cell", "model"])
    assert out.loc[("random", "ecfp_hgb"), "margin"] == pytest.approx(0.4)
    assert out.loc[("target_cold", "ecfp_hgb"), "margin"] == pytest.approx(-0.1)
