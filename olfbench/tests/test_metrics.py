"""Metrics. Each test encodes a claim that metrics.py makes in prose.

A docstring that says "pooled AUC rewards knowing which receptors are promiscuous"
is an assertion about behaviour. Here it becomes an assertion the machine checks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from olfbench import metrics as M


# ------------------------------------------------------- pooled vs within-target
def test_pooled_auc_rewards_base_rate_knowledge_and_within_target_does_not():
    """The promiscuity oracle: a 'model' that scores every pair by its receptor's
    active rate and knows nothing about chemistry.

    Receptor A is 80% active, receptor B is 10% active. Pooled AUC lands near 0.85.
    Within-target AUC is exactly 0.5, because inside one receptor every score is
    identical. The gap IS the base-rate signal, and this is why both are reported.
    """
    test = pd.DataFrame({
        "target_id": ["A"] * 10 + ["B"] * 10,
        "y": [1] * 8 + [0] * 2 + [1] * 1 + [0] * 9,
    })
    s = np.array([0.8] * 10 + [0.1] * 10)

    assert M.auc(test.y, s) == pytest.approx(0.8535, abs=1e-3)
    within, n = M.within_target_auc(test, s)
    assert within == pytest.approx(0.5, abs=1e-9)
    assert n == 2


def test_within_target_auc_skips_single_class_targets():
    """A receptor with no actives has no AUC. It must be dropped, not counted as 0.5."""
    test = pd.DataFrame({"target_id": ["A"] * 4 + ["B"] * 4,
                         "y": [1, 1, 0, 0] + [0, 0, 0, 0]})
    s = np.array([0.9, 0.8, 0.2, 0.1, 0.5, 0.5, 0.5, 0.5])
    within, n = M.within_target_auc(test, s)
    assert n == 1, "the all-inactive receptor should not be scored"
    assert within == pytest.approx(1.0)


# ----------------------------------------------------------------- tier stratum
def test_pooled_auc_can_sit_below_chance_while_every_stratum_is_perfect():
    """The molOR c82 pathology, reduced.

    Two assay tiers. ec50 is 50% active and the model scores it LOW; primary is 10%
    active and the model scores it HIGH. Inside each tier the ranking is perfect
    (AUC 1.0). Pooled, it is 0.464 -- below chance.

    NOTE, and this is a real observation about by_tier(): tier_spread is 0.0 here,
    because both strata score 1.0. So spread alone does NOT catch this case. The
    quantity that does is tier_oracle_auc (0.738), which says assay identity is
    doing the ranking. Worth reflecting in the by_tier docstring, which currently
    calls spread "THE FLAG".
    """
    test = pd.DataFrame({
        "target_id": ["A"] * 20,
        "tier": ["ec50"] * 10 + ["primaryScreening"] * 10,
        "y": [1] * 5 + [0] * 5 + [1] * 1 + [0] * 9,
    })
    s = np.array([0.3] * 5 + [0.2] * 5 + [0.9] * 1 + [0.8] * 9)

    assert M.auc(test.y, s) == pytest.approx(0.4643, abs=1e-3)

    out = M.by_tier(test, s)
    assert out["n_tiers_scored"] == 2
    assert out["tier_min_auc"] == pytest.approx(1.0)
    assert out["tier_max_auc"] == pytest.approx(1.0)
    assert out["tier_spread"] == pytest.approx(0.0)
    assert out["tier_oracle_auc"] == pytest.approx(0.7381, abs=1e-3)


def test_by_tier_returns_fixed_width_fields_when_there_is_no_tier_column():
    """The CSV schema must not depend on which tiers a fold happens to contain."""
    test = pd.DataFrame({"target_id": ["A"] * 4, "y": [1, 1, 0, 0]})
    s = np.array([0.9, 0.8, 0.2, 0.1])
    out = M.by_tier(test, s)
    assert set(out) == {"n_tiers_scored", "tier_min_auc", "tier_max_auc",
                        "tier_spread", "tier_oracle_auc", "tier_detail"}
    assert out["n_tiers_scored"] == 0
    assert np.isnan(out["tier_spread"])


# ---------------------------------------------------------------- bootstrap / CI
def test_cluster_bootstrap_is_wider_than_resampling_pairs():
    """metrics.py claims resampling pairs independently understates the interval when
    one receptor supplies hundreds of them. Assert the clustered CI is the wider one."""
    rng = np.random.default_rng(0)
    test = pd.DataFrame({
        "target_id": ["A"] * 200 + [f"B{i}" for i in range(20)],
        "y": [1] * 100 + [0] * 100 + list(rng.integers(0, 2, 20)),
    })
    s = np.concatenate([rng.normal(1.0, 1.0, 100), rng.normal(0.0, 1.0, 100),
                        rng.normal(0.5, 1.0, 20)])

    lo_c, hi_c = M.bootstrap_ci(test, s, by="target_id", n_boot=400, seed=0)
    lo_p, hi_p = M.bootstrap_ci(test, s, by=None, n_boot=400, seed=0)
    assert (hi_c - lo_c) > (hi_p - lo_p), "clustered CI was not wider than the naive one"


# -------------------------------------------------------------------- the margin
def test_paired_delta_calls_a_consistent_margin_significant():
    per_fold = pd.DataFrame(
        [dict(fold_id=f"f{k}", model="arm", pooled_auc=0.70 + 0.001 * k) for k in range(12)]
        + [dict(fold_id=f"f{k}", model="floor", pooled_auc=0.65 + 0.001 * k) for k in range(12)]
    )
    out = M.paired_delta(per_fold, "arm", "floor", n_boot=500)
    assert out["n_folds"] == 12
    assert out["margin"] == pytest.approx(0.05, abs=1e-9)
    assert out["folds_won"] == 12
    assert out["significant"] is True


def test_paired_delta_calls_a_straddling_margin_not_significant():
    deltas = [+0.05, -0.05, +0.04, -0.04, +0.03, -0.03, +0.02, -0.02, +0.01, -0.01]
    per_fold = pd.DataFrame(
        [dict(fold_id=f"f{k}", model="arm", pooled_auc=0.70 + d) for k, d in enumerate(deltas)]
        + [dict(fold_id=f"f{k}", model="floor", pooled_auc=0.70) for k in range(len(deltas))]
    )
    out = M.paired_delta(per_fold, "arm", "floor", n_boot=1000)
    assert out["margin"] == pytest.approx(0.0, abs=1e-9)
    assert out["significant"] is False
    assert out["ci_lo"] < 0 < out["ci_hi"]


def test_paired_delta_refuses_a_missing_arm():
    per_fold = pd.DataFrame([dict(fold_id="f0", model="arm", pooled_auc=0.7)])
    with pytest.raises(KeyError, match="need both"):
        M.paired_delta(per_fold, "arm", "floor")


def test_score_reports_a_negative_result_without_crashing():
    """An arm below chance must produce a number, not an exception."""
    test = pd.DataFrame({"target_id": ["A"] * 6, "y": [1, 1, 1, 0, 0, 0]})
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    out = M.score(test, s)
    assert out["pooled_auc"] == pytest.approx(0.0)
    assert out["n_test"] == 6 and out["n_test_actives"] == 3


# ------------------------------------------------- the confound must reach the data
# summarise() already printed a tier-confound warning. A warning on stdout and a number
# in a CSV do not travel together: whoever opens the summary later reads pooled_auc with
# nothing telling them a quarter of the folds were partly scoring assay identity. These
# pin the confound into the returned frame, and pin the ranking to the paired margin --
# the one statistic a tier base rate cannot inflate, because it lifts arm and floor
# together on the same held rows.
def _per_fold(n_folds=20, n_confounded=6, arm_margin=-0.02):
    """A per-fold frame with a floor, one arm, and a known number of confounded folds."""
    rows = []
    rng = np.random.default_rng(0)
    for k in range(n_folds):
        oracle = 0.90 if k < n_confounded else 0.50
        base = 0.80 + rng.normal(0, 0.01)
        for model, auc in (("molecule_marginal", base), ("arm", base + arm_margin)):
            rows.append(dict(fold_id=f"f{k}", model=model, status="ok",
                             pooled_auc=auc, within_target_auc=auc, auprc=0.3,
                             fit_seconds=0.1, tier_oracle_auc=oracle,
                             tier_min_auc=auc - 0.1, tier_spread=0.2))
    return pd.DataFrame(rows)


def test_summarise_records_the_tier_confound_as_columns_not_only_as_a_warning():
    from olfbench.run import TIER_CONFOUND_CUTOFF, summarise
    s = summarise(_per_fold(n_folds=20, n_confounded=6))
    for col in ("pooled_auc_clean", "n_folds_clean", "n_folds_tier_confounded",
                "tier_oracle_mean", "tier_confound_cutoff", "margin_clean"):
        assert col in s.columns, f"{col} missing -- the confound stayed in the log"
    assert (s.n_folds_tier_confounded == 6).all()
    assert (s.n_folds_clean == 14).all()
    assert (s.tier_confound_cutoff == TIER_CONFOUND_CUTOFF).all()


def test_pooled_auc_clean_excludes_exactly_the_confounded_folds():
    """The clean mean must be taken over the unconfounded folds and nothing else."""
    from olfbench.run import summarise
    pf = _per_fold(n_folds=20, n_confounded=6)
    s = summarise(pf).set_index("model")
    ok = pf[pf.status == "ok"]
    clean_ids = set(ok[ok.tier_oracle_auc <= 0.70].fold_id)
    for m in ("arm", "molecule_marginal"):
        want = ok[(ok.model == m) & ok.fold_id.isin(clean_ids)].pooled_auc.mean()
        assert s.loc[m, "pooled_auc_clean"] == pytest.approx(want)
        assert s.loc[m, "pooled_auc"] != pytest.approx(want), (
            "clean and all-fold means coincide; the fixture is not exercising the split")


def test_margin_and_pooled_auc_rank_identically_on_the_common_fold_set():
    """An invariant worth stating, because it is easy to believe otherwise.

    Over the folds common to every arm, paired_delta reduces to
    mean(arm) - mean(floor): a constant offset per table. So ranking a summary by
    margin and ranking it by pooled_auc CANNOT disagree, and choosing the margin as
    the sort key buys nothing on its own. Anyone reaching for "sort by the paired
    number instead" as a fix for the tier confound is fixing nothing -- the confound
    is addressed by the margin being paired at all, and reported by the _clean
    columns, not by the order of rows.
    """
    from olfbench.run import summarise
    s = summarise(_per_fold(arm_margin=-0.02))
    assert list(s.model) == ["molecule_marginal", "arm"]
    assert s.margin.is_monotonic_decreasing
    assert s.pooled_auc.is_monotonic_decreasing, (
        "margin order and pooled_auc order diverged; the offset identity no longer "
        "holds, so the sort key now matters and the docstring above is stale")
    floor_auc = float(s.loc[s.model == "molecule_marginal", "pooled_auc"].iloc[0])
    for _, r in s.iterrows():
        assert r["margin"] == pytest.approx(r["pooled_auc"] - floor_auc, abs=1e-12)


def test_summarise_still_works_when_no_tier_information_exists():
    """Datasets with no assay tier must not acquire confound columns claiming zero."""
    from olfbench.run import summarise
    pf = _per_fold().drop(columns=["tier_oracle_auc", "tier_min_auc", "tier_spread"])
    s = summarise(pf)
    assert "n_folds_tier_confounded" not in s.columns, (
        "a dataset with no tiers must not report 0 confounded folds -- absent and "
        "zero are different claims")
    assert len(s) == 2
