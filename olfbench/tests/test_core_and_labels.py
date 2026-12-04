"""Contracts that make a result row mean something.

core.py: a Dataset that validates its own shape, a Fold that cannot overlap, and a
fingerprint that changes when the data changes. labels.py: the threshold decisions
that move the answer and therefore have to be pinned.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from olfbench import labels as L
from olfbench.core import Dataset, Fold
from olfbench.tests.conftest import make_receptor_dataset


# ------------------------------------------------------------------ Fold contract
def test_fold_rejects_a_pair_that_is_in_both_train_and_test():
    with pytest.raises(ValueError, match="in both train and test"):
        Fold(np.array([0, 1, 2]), np.array([2, 3]), "random", "bad")


def test_fold_describe_reports_how_much_of_the_test_set_is_unseen(ds):
    train = np.flatnonzero(ds.pairs.target_id != "R5")
    test = np.flatnonzero(ds.pairs.target_id == "R5")
    d = Fold(train, test, "target_cold", "f").describe(ds)
    assert d["frac_test_targets_unseen"] == pytest.approx(1.0)
    assert d["n_test_targets"] == 1


# --------------------------------------------------------------- Dataset contract
def test_dataset_rejects_labels_that_are_not_zero_one():
    ds = make_receptor_dataset()
    bad = ds.pairs.copy()
    bad.loc[0, "y"] = 2
    with pytest.raises(ValueError, match="y must be 0/1"):
        Dataset(name="bad", pairs=bad, molecules=ds.molecules, targets=ds.targets,
                target_kind="receptor", label_origin="binary", citation="x")


def test_dataset_rejects_a_pair_pointing_at_a_missing_molecule():
    ds = make_receptor_dataset()
    bad = ds.pairs.copy()
    bad.loc[0, "mol_id"] = "M_DOES_NOT_EXIST"
    with pytest.raises(ValueError, match="absent from molecules"):
        Dataset(name="bad", pairs=bad, molecules=ds.molecules, targets=ds.targets,
                target_kind="receptor", label_origin="binary", citation="x")


def test_dataset_requires_a_sequence_column_for_receptor_targets():
    ds = make_receptor_dataset()
    with pytest.raises(ValueError, match="requires a sequence column"):
        Dataset(name="bad", pairs=ds.pairs, molecules=ds.molecules,
                targets=ds.targets.drop(columns=["sequence"]),
                target_kind="receptor", label_origin="binary", citation="x")


def test_dataset_rejects_an_unknown_target_kind():
    ds = make_receptor_dataset()
    with pytest.raises(ValueError, match="target_kind"):
        Dataset(name="bad", pairs=ds.pairs, molecules=ds.molecules, targets=ds.targets,
                target_kind="glomerulus", label_origin="binary", citation="x")


# -------------------------------------------------------------------- fingerprint
def test_fingerprint_is_stable_across_identical_builds():
    assert make_receptor_dataset().fingerprint() == make_receptor_dataset().fingerprint()


def test_fingerprint_changes_when_a_single_label_flips(ds):
    flipped = ds.pairs.copy()
    flipped.loc[0, "y"] = 1 - flipped.loc[0, "y"]
    other = Dataset(name=ds.name, pairs=flipped, molecules=ds.molecules,
                    targets=ds.targets, target_kind="receptor",
                    label_origin="binary", citation="x")
    assert ds.fingerprint() != other.fingerprint(), (
        "a result row carrying this fingerprint would not name its input")


def test_fingerprint_changes_when_a_smiles_is_corrected(ds):
    """The v1 gap. Correcting one SMILES moves the ECFP, the Tanimoto matrix, the
    molecule clusters, the folds and every AUC -- so it must move the fingerprint."""
    fixed = ds.molecules.copy()
    fixed.loc[0, "smiles"] = "CCCCCCO"          # was CCO
    other = Dataset(name=ds.name, pairs=ds.pairs, molecules=fixed, targets=ds.targets,
                    target_kind="receptor", label_origin="binary", citation="x")
    assert ds.fingerprint() != other.fingerprint()


def test_fingerprint_changes_when_a_receptor_sequence_is_updated(ds):
    updated = ds.targets.copy()
    updated.loc[0, "sequence"] = updated.loc[0, "sequence"][:-1] + "W"
    other = Dataset(name=ds.name, pairs=ds.pairs, molecules=ds.molecules, targets=updated,
                    target_kind="receptor", label_origin="binary", citation="x")
    assert ds.fingerprint() != other.fingerprint()


def test_fingerprint_ignores_an_entity_no_pair_references(ds):
    """The other half of the contract. An unused molecule cannot change a result,
    so it must not change the fingerprint -- otherwise the field cries wolf."""
    extra = pd.concat([ds.molecules,
                       pd.DataFrame([dict(mol_id="M_UNUSED", smiles="CCCCCCCCCC")])],
                      ignore_index=True)
    other = Dataset(name=ds.name, pairs=ds.pairs, molecules=extra, targets=ds.targets,
                    target_kind="receptor", label_origin="binary", citation="x")
    assert ds.fingerprint() == other.fingerprint()


def test_fingerprint_ignores_row_order(ds):
    """A loader that sorts differently describes the same data."""
    shuffled = Dataset(
        name=ds.name, pairs=ds.pairs,
        molecules=ds.molecules.iloc[::-1].reset_index(drop=True),
        targets=ds.targets.iloc[::-1].reset_index(drop=True),
        target_kind="receptor", label_origin="binary", citation="x")
    assert ds.fingerprint() == shuffled.fingerprint()


def test_fingerprint_is_version_tagged_and_filename_safe(ds):
    """The string names cache files on a Windows volume, so it must not contain ':'."""
    fp = ds.fingerprint()
    assert fp.startswith("v2-")
    assert ":" not in fp
    assert len(fp) == len("v2-") + 16


def test_percept_fingerprint_works_without_a_sequence_column(percept_ds):
    fp = percept_ds.fingerprint()
    assert fp.startswith("v2-") and len(fp) == 19


def test_summary_carries_the_fields_a_result_row_needs(ds):
    s = ds.summary()
    for k in ("dataset", "label_policy", "n_pairs", "active_rate",
              "supports_target_cold", "fingerprint", "citation"):
        assert k in s


# ------------------------------------------------------------------ label policies
def test_native_binary_refuses_a_continuous_column():
    with pytest.raises(ValueError, match="not already 0/1"):
        L.apply("native_binary", pd.Series([0.0, 0.5, 1.0]))


def test_signed_and_absolute_spike_policies_disagree_on_inhibition():
    """Hallem/Carey spike rates go negative when an odorant INHIBITS the neuron.
    delta_spikes scores that 0; abs_delta_spikes scores it 1. Both are legitimate
    questions and the test exists so neither becomes a silent default."""
    v = pd.Series([-80.0, -10.0, 10.0, 80.0])
    signed = L.apply("delta_spikes", v, threshold=50.0)
    absolute = L.apply("abs_delta_spikes", v, threshold=50.0)
    assert list(signed) == [0, 0, 0, 1]
    assert list(absolute) == [1, 0, 0, 1]


def test_ec50_cutoff_scores_an_unfitted_curve_as_inactive():
    v = pd.Series([1e-6, 100e-6, 500e-6, np.nan])
    assert list(L.apply("ec50_cutoff", v, threshold=100e-6)) == [1, 1, 0, 0]


def test_percentile_policy_fixes_the_active_rate_within_every_target():
    """The control policy's defining property: it removes promiscuity from the labels.
    Target B's values are 100x target A's, yet both end with the same active rate."""
    values = pd.Series(list(range(10)) + [v * 100 for v in range(10)], dtype=float)
    groups = pd.Series(["A"] * 10 + ["B"] * 10)
    y = L.apply("percentile", values, threshold=0.90, groups=groups)
    rate_a, rate_b = y[:10].mean(), y[10:].mean()
    assert rate_a == rate_b, f"A {rate_a} vs B {rate_b}"
    assert 0 < rate_a < 1


def test_sweep_active_rate_is_monotone_in_the_threshold():
    """A headline number on a continuous dataset is not reportable until it survives
    the sweep -- so the sweep itself has to behave."""
    v = pd.Series(np.linspace(-100, 100, 201))
    out = L.sweep("delta_spikes", v, [0.0, 25.0, 50.0, 75.0])
    assert list(out.active_rate) == sorted(out.active_rate, reverse=True)
    assert (out.n == 201).all()


def test_unknown_policy_is_refused_by_name():
    with pytest.raises(KeyError, match="unknown label policy"):
        L.apply("vibes", pd.Series([1.0]))


# -------------------------------------------------- which arms a dataset admits
# These pin run.arm_is_defined(), the rule that decides whether an arm appears in a
# results table at all. It replaced a single needs_target_representation flag that
# could not distinguish "needs residues" from "needs to have seen this target", and
# so skipped the receptor-blind floors on exactly the datasets where they are the
# only baseline available. Getting this wrong does not raise -- it silently shrinks
# the comparison, which is the kind of error a results table cannot show you.
def _registered():
    import olfbench  # noqa: F401  -- populates MODELS
    from olfbench.core import MODELS
    return MODELS


def test_every_registered_arm_declares_a_known_target_feature_source():
    bad = {n: c.target_feature_source for n, c in _registered().items()
           if c.target_feature_source not in (None, "identity", "sequence")}
    assert not bad, f"unknown target_feature_source: {bad}"


def test_sequence_arms_are_undefined_on_percepts_and_identity_arms_are_not(percept_ds, ds):
    from olfbench.run import arm_is_defined
    models = _registered()
    seq = [n for n, c in models.items() if c.target_feature_source == "sequence"]
    ident = [n for n, c in models.items() if c.target_feature_source == "identity"]
    assert seq and ident, "fixture assumes both kinds of arm are registered"

    for n in seq:
        assert not arm_is_defined(models[n], percept_ds), f"{n} must be skipped on percepts"
        assert arm_is_defined(models[n], ds), f"{n} must run on receptors"
    for n in ident:
        assert arm_is_defined(models[n], percept_ds), (
            f"{n} is an identity tag -- it needs the target SEEN, not sequenced, so it "
            "must stay in as a floor on a perceptual dataset")


def test_the_receptor_blind_floor_survives_on_a_percept_dataset(percept_ds):
    """ecfp_randomtag_hgb is the floor the headline receptor-cold claim is measured
    against. If it were skipped on perceptual data there would be no floor there at
    all, and a weak model would look like the best available."""
    from olfbench.run import arm_is_defined
    models = _registered()
    assert "ecfp_randomtag_hgb" in models
    assert arm_is_defined(models["ecfp_randomtag_hgb"], percept_ds)


def test_arms_with_no_target_features_run_everywhere(percept_ds):
    """Molecule-only and marginal arms read no target representation at all."""
    from olfbench.run import arm_is_defined
    for n, c in _registered().items():
        if c.target_feature_source is None:
            assert arm_is_defined(c, percept_ds), f"{n} needs nothing from the target"
