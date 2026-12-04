"""Metrics. Pooled AUC is the field's number; it is not sufficient on its own.

POOLED vs WITHIN-TARGET. Pooled AUC over a held-out set containing many receptors
rewards knowing which receptors are promiscuous, which is base-rate knowledge, not
pair prediction. Within-target AUC averages per-receptor AUCs and is blind to that.
Both are always reported. Where they disagree, the disagreement is the finding.

Positives are ~5.7% of M2OR, so AUPRC is reported too; AUC flatters a model on
imbalanced data in a way AUPRC does not.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import spearmanr

N_BOOT = 2000


def auc(y, s):
    y = np.asarray(y)
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def auprc(y, s):
    y = np.asarray(y)
    return average_precision_score(y, s) if len(np.unique(y)) == 2 else np.nan


def within_target_auc(test: pd.DataFrame, s: np.ndarray):
    s = np.asarray(s)
    vals = [auc(g.y.to_numpy(), s[np.asarray(g.index)])
            for _, g in test.reset_index(drop=True).groupby("target_id")]
    vals = [v for v in vals if not np.isnan(v)]
    return (float(np.mean(vals)) if vals else np.nan), len(vals)


def bootstrap_ci(test, s, by="target_id", n_boot=N_BOOT, seed=0):
    """Cluster bootstrap over targets by default. Resampling pairs independently
    understates the interval when one receptor supplies hundreds of them."""
    rng = np.random.default_rng(seed)
    y, s = test.y.to_numpy(), np.asarray(s)
    if by is None:
        draws = (rng.integers(0, len(y), len(y)) for _ in range(n_boot))
    else:
        groups = [np.flatnonzero(test[by].to_numpy() == k) for k in test[by].unique()]
        draws = (np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
                 for _ in range(n_boot))
    v = np.array([auc(y[i], s[i]) for i in draws])
    v = v[~np.isnan(v)]
    if v.size == 0:
        return np.nan, np.nan
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def by_tier(test: pd.DataFrame, s: np.ndarray, col: str = "tier") -> dict:
    """AUC computed separately inside each label-quality stratum.

    WHY THIS EXISTS. Pooled AUC over a held-out set is only interpretable when every
    stratum in it ranks the same way. M2OR mixes three assay tiers whose base rates
    differ by an order of magnitude (ec50 22.1% active, primaryScreening 4.4%,
    secondaryScreening 3.5% across the whole set). A receptor cluster whose ec50 rows
    are 53.6% active and whose primary rows are 2.3% active makes "which assay was
    this row measured in" a near-perfect predictor of the label -- and a model that
    sees only (molecule, sequence) cannot know it. Pooled AUC then scores a quantity
    outside the model's input, and can land BELOW 0.5 while the model is above 0.9
    inside every stratum. Observed on molOR cluster c82: pooled 0.264,
    primaryScreening 0.910, ec50 0.224.

    Returns fixed-width fields so the CSV schema does not depend on which tiers a
    fold happens to contain:
      tier_min_auc / tier_max_auc : worst and best stratum
      tier_spread                 : max - min. THE FLAG. Large spread => pooled is
                                    an average over strata that disagree, and should
                                    not be quoted alone.
      tier_oracle_auc             : AUC obtained by scoring each pair with its own
                                    stratum's active rate IN THIS FOLD. An oracle --
                                    it reads test labels -- so it is an upper bound on
                                    how much of the fold's rankable signal is assay
                                    identity rather than chemistry. Never a model.
      tier_detail                 : JSON {tier: [n, active_rate, auc]}
    """
    out = dict(n_tiers_scored=0, tier_min_auc=np.nan, tier_max_auc=np.nan,
               tier_spread=np.nan, tier_oracle_auc=np.nan, tier_detail="")
    if col not in test.columns or test[col].isna().all():
        return out
    s = np.asarray(s, dtype=float)
    t = test.reset_index(drop=True)
    y = t.y.to_numpy()
    detail, aucs = {}, []
    for tier, g in t.groupby(col, dropna=True):
        idx = np.asarray(g.index)
        a = auc(g.y.to_numpy(), s[idx])
        detail[str(tier)] = [int(len(g)), round(float(g.y.mean()), 4),
                             (None if np.isnan(a) else round(float(a), 4))]
        if not np.isnan(a):
            aucs.append(a)
    rate = t.groupby(col).y.transform("mean").to_numpy()
    out.update(n_tiers_scored=len(aucs), tier_detail=json.dumps(detail, sort_keys=True),
               tier_oracle_auc=auc(y, rate))
    if aucs:
        out.update(tier_min_auc=float(min(aucs)), tier_max_auc=float(max(aucs)),
                   tier_spread=float(max(aucs) - min(aucs)))
    return out


def score(test: pd.DataFrame, s: np.ndarray, with_ci=False, seed=0, tiers=True) -> dict:
    y = test.y.to_numpy()
    w, n_t = within_target_auc(test, s)
    out = dict(pooled_auc=auc(y, s), within_target_auc=w, auprc=auprc(y, s),
               n_targets_scored=n_t, n_test=len(y), n_test_actives=int(y.sum()),
               test_active_rate=float(y.mean()))
    if tiers:
        out.update(by_tier(test, s))
    if "value" in test.columns and test.value.notna().any():
        m = test.value.notna().to_numpy()
        out["spearman_vs_value"] = float(spearmanr(test.value[m], np.asarray(s)[m]).statistic)
    if with_ci:
        out["ci_lo"], out["ci_hi"] = bootstrap_ci(test, s, seed=seed)
    return out


def paired_delta(per_fold: pd.DataFrame, arm: str, floor: str, metric="pooled_auc",
                 n_boot=N_BOOT, seed=0) -> dict:
    """Fold-paired difference arm - floor, with a bootstrap CI over FOLDS.

    This is the reportable quantity. An absolute AUC on a cold split is not
    interpretable without the floor measured on the same held pairs.
    """
    p = per_fold.pivot_table(index="fold_id", columns="model", values=metric)
    if arm not in p.columns or floor not in p.columns:
        raise KeyError(f"need both {arm!r} and {floor!r}; have {list(p.columns)}")
    d = (p[arm] - p[floor]).dropna().to_numpy()
    if d.size == 0:
        return dict(arm=arm, floor=floor, metric=metric, n_folds=0)
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return dict(arm=arm, floor=floor, metric=metric, n_folds=int(d.size),
                margin=float(d.mean()), ci_lo=float(np.percentile(boot, 2.5)),
                ci_hi=float(np.percentile(boot, 97.5)),
                folds_won=int((d > 0).sum()),
                significant=bool(np.percentile(boot, 2.5) > 0 or np.percentile(boot, 97.5) < 0))
