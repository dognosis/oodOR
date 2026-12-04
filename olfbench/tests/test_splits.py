"""The leak guarantee. If one file in this suite matters, it is this one.

olfbench's entire claim is that a cold split is cold -- that no training entity
exceeds `cutoff` similarity against any held-out entity. These tests assert that
claim three ways:

  1. on a similarity matrix built by hand, where the right answer is known;
  2. end to end through target_cold(), with a near-duplicate receptor planted;
  3. against audit(), including a fold that IS leaky, to prove the detector fires.

(3) is the one people skip. A detector only ever shown clean data is untested.
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from olfbench import splits as S
from olfbench.core import Fold
from olfbench.tests.conftest import NEAR_DUP_IDENTITY, make_receptor_dataset

# Per-test, NOT module level. The cut itself is tested on hand-written similarity
# matrices and needs neither library; skipping the whole module when edlib is absent
# would silently drop the three tests that need no dependency at all -- including the
# chain test, which is the tripwire on method="single".
needs_edlib = pytest.mark.skipif(
    importlib.util.find_spec("edlib") is None, reason="sequence identity needs edlib")
needs_rdkit = pytest.mark.skipif(
    importlib.util.find_spec("rdkit") is None, reason="ECFP needs rdkit")


# --------------------------------------------------------------- the cut itself
def test_single_linkage_keeps_a_near_duplicate_pair_together():
    """0.95 similar is above the 0.60 cutoff, so they are ONE cluster and can never
    land on opposite sides of a split."""
    sim = np.array([
        [1.00, 0.95, 0.10, 0.10],
        [0.95, 1.00, 0.10, 0.10],
        [0.10, 0.10, 1.00, 0.55],
        [0.10, 0.10, 0.55, 1.00],
    ], dtype=np.float32)
    cl = S._clusters(sim, 0.60)
    assert cl[0] == cl[1], "a 0.95-similar pair was split across clusters"
    assert cl[2] != cl[3], "a 0.55-similar pair was merged below the cutoff"


def test_single_linkage_follows_a_chain():
    """A-B = 0.65 and B-C = 0.65 but A-C = 0.20. Single linkage puts all three in one
    cluster; AVERAGE linkage would not, and that is exactly the bug this repo measured
    (average linkage left 383 cross-cluster pairs above 60%). This test is what stops
    someone 'simplifying' method='single' to method='average' later."""
    sim = np.array([
        [1.00, 0.65, 0.20],
        [0.65, 1.00, 0.65],
        [0.20, 0.65, 1.00],
    ], dtype=np.float32)
    cl = S._clusters(sim, 0.60)
    assert len(set(cl)) == 1, f"chain broken: got clusters {cl}"


@pytest.mark.parametrize("seed", range(8))
def test_cross_cluster_similarity_is_always_below_cutoff(seed):
    """The property, asserted on random matrices rather than one lucky example.

    For every pair of entities in DIFFERENT clusters, similarity < cutoff. This is
    the mathematical guarantee single linkage provides and the one thing the whole
    benchmark rests on.
    """
    rng = np.random.default_rng(seed)
    n, cutoff = 25, 0.60
    sim = rng.random((n, n)).astype(np.float32)
    sim = (sim + sim.T) / 2
    np.fill_diagonal(sim, 1.0)

    cl = S._clusters(sim, cutoff)
    diff = cl[:, None] != cl[None, :]
    assert sim[diff].size == 0 or sim[diff].max() < cutoff, (
        f"cross-cluster max {sim[diff].max():.3f} >= cutoff {cutoff}")


# ------------------------------------------------------- end to end, real sequences
@needs_edlib
def test_planted_near_duplicate_receptors_share_a_cluster(ds):
    """R0 and R1 differ at 2 of 150 residues. Through the real sequence_identity()
    path they must come out as one cluster."""
    cl = S.entity_clusters(ds, "target", S.SEQ_CUTOFF)
    assert cl["R0"] == cl["R1"]

    sim = S.sequence_identity([ds.targets.sequence[0], ds.targets.sequence[1]])
    assert sim[0, 1] == pytest.approx(NEAR_DUP_IDENTITY, abs=1e-6)


@needs_edlib
def test_target_cold_never_separates_the_near_duplicate(ds):
    """The end-to-end version: across EVERY fold, R0 and R1 are on the same side."""
    folds = S.target_cold(ds, min_per_class=2)
    assert folds, "no scoreable target_cold folds were produced"
    for f in folds:
        tr = set(ds.pairs.iloc[f.train].target_id)
        te = set(ds.pairs.iloc[f.test].target_id)
        held = te - tr
        assert not ({"R0", "R1"} & held) or {"R0", "R1"} <= held, (
            f"fold {f.fold_id} held one of R0/R1 while the other stayed in training")


@needs_edlib
def test_audit_reports_no_violations_on_a_real_cold_fold(ds):
    for f in S.target_cold(ds, min_per_class=2):
        a = S.audit(ds, f, "target", S.SEQ_CUTOFF)
        assert a["n_violations_target"] == 0, f"{f.fold_id}: {a}"
        assert a["max_target_sim_across_split"] < S.SEQ_CUTOFF


@needs_edlib
def test_audit_fires_on_a_fold_that_is_actually_leaky(ds):
    """Build the OR4F bug on purpose: hold out R1 by NAME while its 98.67%-identical
    twin R0 stays in training. audit() must report the violation.

    Without this test the suite proves only that audit() returns zero -- which a
    function returning zero unconditionally would also do.
    """
    pairs = ds.pairs
    test_idx = np.flatnonzero(pairs.target_id == "R1")
    train_idx = np.flatnonzero(pairs.target_id != "R1")
    leaky = Fold(train_idx, test_idx, "target_cold", "leaky_by_name")

    a = S.audit(ds, leaky, "target", S.SEQ_CUTOFF)
    assert a["n_held_targets"] == 1
    assert a["n_violations_target"] >= 1, "audit missed a planted near-duplicate leak"
    assert a["max_target_sim_across_split"] == pytest.approx(NEAR_DUP_IDENTITY, abs=1e-6)


@needs_edlib
def test_merging_small_clusters_preserves_the_guarantee(ds):
    """_cold()'s docstring claims merging small clusters into one fold does not weaken
    the holdout, because the guarantee is a property of the cut. min_per_class=3 forces
    every cluster into the merge path on this fixture (each receptor has 2 actives)."""
    folds = S.target_cold(ds, min_per_class=3, merge_small=True)
    if not folds:
        pytest.skip("fixture produced no merged folds at min_per_class=3")
    assert any(f.meta["merged"] for f in folds), "expected at least one merged fold"
    for f in folds:
        a = S.audit(ds, f, "target", S.SEQ_CUTOFF)
        assert a["n_violations_target"] == 0, f"merging leaked in {f.fold_id}: {a}"


# ------------------------------------------------- the two audit paths must agree
@needs_edlib
def test_audit_slice_and_recompute_give_the_same_answer(ds):
    """audit() now SLICES the cached similarity matrix instead of recomputing it.

    That is a ~100x saving on a target-cold grid and the reason the check can default
    on, but it buys speed with an assumption: that row k of the cached matrix is the
    same entity as position k of the index _entity_similarity() returns. Nothing in
    the other audit tests would notice if that mapping were off -- a wrong slice still
    returns plausible numbers, and a wrong slice that happens to read below-cutoff
    cells certifies a leaky fold as clean.

    So the recompute path is kept as the reference and pinned against the fast one.
    Both must agree on every fold, to the float.
    """
    folds = S.target_cold(ds, min_per_class=2)
    assert folds, "no scoreable target_cold folds were produced"
    for f in folds:
        fast = S.audit(ds, f, "target", S.SEQ_CUTOFF)
        slow = S.audit(ds, f, "target", S.SEQ_CUTOFF, recompute=True)
        assert fast["n_held_targets"] == slow["n_held_targets"], f.fold_id
        assert fast["n_violations_target"] == slow["n_violations_target"], f.fold_id
        assert fast["max_target_sim_across_split"] == pytest.approx(
            slow["max_target_sim_across_split"], abs=1e-6), f.fold_id


@needs_edlib
def test_both_audit_paths_catch_the_planted_leak(ds):
    """The leak-by-name fold, through both paths. The fast path must not be the one
    that lets OR4F through."""
    test_idx = np.flatnonzero(ds.pairs.target_id == "R1")
    train_idx = np.flatnonzero(ds.pairs.target_id != "R1")
    leaky = Fold(train_idx, test_idx, "target_cold", "leaky_by_name")
    for recompute in (False, True):
        a = S.audit(ds, leaky, "target", S.SEQ_CUTOFF, recompute=recompute)
        assert a["n_violations_target"] >= 1, f"recompute={recompute} missed the leak"
        assert a["max_target_sim_across_split"] == pytest.approx(
            NEAR_DUP_IDENTITY, abs=1e-6)


@needs_rdkit
def test_audit_paths_agree_on_the_molecule_axis_too(ds):
    """Same check on Tanimoto. The two axes read different cache keys and different
    similarity functions, so agreement on one does not imply agreement on the other."""
    folds = S.molecule_cold(ds, min_per_class=2)
    if not folds:
        pytest.skip("fixture produced no scoreable molecule_cold folds")
    for f in folds:
        fast = S.audit(ds, f, "molecule", S.MOL_CUTOFF)
        slow = S.audit(ds, f, "molecule", S.MOL_CUTOFF, recompute=True)
        assert fast["n_violations_molecule"] == slow["n_violations_molecule"], f.fold_id
        assert fast["max_molecule_sim_across_split"] == pytest.approx(
            slow["max_molecule_sim_across_split"], abs=1e-6), f.fold_id


@needs_edlib
def test_audit_raises_rather_than_misindexing_an_unknown_entity(ds, monkeypatch):
    """If the cached index and the fold ever disagree about which entities exist,
    Index.get_indexer returns -1 -- a legal numpy index pointing at the LAST row. The
    audit would then compare the wrong entities and report a clean number. It must
    raise instead."""
    real = S._entity_similarity

    def truncated(dataset, axis):
        sim, idx = real(dataset, axis)
        return sim[:-1, :-1], idx[:-1]      # drop one entity the folds still contain

    monkeypatch.setattr(S, "_entity_similarity", truncated)
    f = S.target_cold(ds, min_per_class=2)[0]
    with pytest.raises(KeyError, match="absent from the target similarity index"):
        S.audit(ds, f, "target", S.SEQ_CUTOFF)


@needs_edlib
def test_audit_reports_zero_violations_on_a_random_split(ds):
    """A random split holds out no entity, so there is no cross-split pair to violate.
    The count must still be PRESENT and 0, not absent: a missing column in a results
    CSV is indistinguishable from a check that was never run."""
    for f in S.random_split(ds, n_folds=3):
        a = S.audit(ds, f, "target", S.SEQ_CUTOFF)
        assert a["n_held_targets"] == 0
        assert a["n_violations_target"] == 0
        assert a["max_target_sim_across_split"] != a["max_target_sim_across_split"]  # NaN


# ------------------------------------------------------------------ declared limits
def test_target_cold_is_undefined_for_percept_targets(percept_ds):
    """A word has no sequence. The benchmark must REFUSE, not fake it."""
    assert percept_ds.supports_target_cold is False
    with pytest.raises(ValueError, match="UNDEFINED"):
        S.build(percept_ds, "target_cold")
    with pytest.raises(ValueError, match="UNDEFINED"):
        S.build(percept_ds, "both_cold")


def test_percept_datasets_still_enter_through_random(percept_ds):
    folds = S.build(percept_ds, "random", n_folds=3)
    assert len(folds) == 3
    assert sum(len(f.test) for f in folds) == len(percept_ds.pairs)


def test_random_split_partitions_every_pair_exactly_once(ds):
    folds = S.random_split(ds, n_folds=5, seed=0)
    covered = np.concatenate([f.test for f in folds])
    assert sorted(covered) == list(range(len(ds.pairs)))
    for f in folds:
        assert len(np.intersect1d(f.train, f.test)) == 0


@needs_edlib
def test_cold_folds_are_reproducible_under_a_seed(ds):
    a = S.target_cold(ds, min_per_class=3, seed=11)
    b = S.target_cold(ds, min_per_class=3, seed=11)
    assert [f.fold_id for f in a] == [f.fold_id for f in b]
    for x, y in zip(a, b):
        assert np.array_equal(x.test, y.test)


# ------------------------------------------------------------------ molecule axis
@needs_rdkit
def test_molecule_cold_holds_out_whole_tanimoto_clusters(ds):
    folds = S.molecule_cold(ds, min_per_class=2)
    if not folds:
        pytest.skip("fixture too small to yield scoreable molecule_cold folds")
    for f in folds:
        a = S.audit(ds, f, "molecule", S.MOL_CUTOFF)
        assert a["n_violations_molecule"] == 0, f"{f.fold_id}: {a}"
