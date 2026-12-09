"""Label policies: how a continuous reading becomes the 0/1 that gets scored.

Some datasets are not binary (Hallem and Carey report spike rates, Mainland luciferase
dose-response). Binarising them is a modelling decision that moves the answer, so the
policy is named and recorded in every result row.

Pooled AUC depends on the threshold through the active rate, and the active rate varies
across targets. A model that ranks targets by promiscuity gains as the threshold moves.
So:

  1. a continuous dataset declares a default policy that matches what its source paper
     called a response;
  2. `sweep()` re-labels at several thresholds, and a headline claim on a continuous
     dataset should survive it;
  3. the continuous value stays in `pairs.value`, so Spearman rho is always available
     beside AUC.

Spike rates are signed: they are the change from the solvent baseline and go negative
when an odorant inhibits the neuron. `delta_spikes` thresholds the signed value
(inhibition is not activation); `abs_delta_spikes` thresholds the magnitude (any
modulation counts). They answer different questions and neither is a silent default.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

POLICIES: dict[str, dict] = {}


def policy(name, *, applies_to, default_threshold=None, doc=""):
    def deco(fn):
        POLICIES[name] = dict(fn=fn, applies_to=applies_to,
                              default_threshold=default_threshold, doc=doc or fn.__doc__)
        return fn
    return deco


@policy("native_binary", applies_to="binary",
        doc="Pass the source's own binary flag through unchanged (M2OR, M2iOR).")
def native_binary(values: pd.Series, threshold=None) -> np.ndarray:
    v = pd.to_numeric(values, errors="raise").to_numpy()
    if not set(np.unique(v)) <= {0, 1}:
        raise ValueError("native_binary applied to a column that is not already 0/1")
    return v.astype(int)


@policy("delta_spikes", applies_to="continuous", default_threshold=50.0,
        doc="Signed spikes/s above solvent baseline >= threshold. Default 50 is the "
            "line Hallem & Carlson 2006 use to call a response strong; Carey 2010 "
            "uses the same scale. Inhibition scores 0.")
def delta_spikes(values: pd.Series, threshold=50.0) -> np.ndarray:
    return (pd.to_numeric(values, errors="coerce").to_numpy() >= threshold).astype(int)


@policy("abs_delta_spikes", applies_to="continuous", default_threshold=50.0,
        doc="|spikes/s above baseline| >= threshold. Counts inhibition as a response. "
            "Use when the question is 'does this odorant engage this neuron at all'.")
def abs_delta_spikes(values: pd.Series, threshold=50.0) -> np.ndarray:
    return (np.abs(pd.to_numeric(values, errors="coerce").to_numpy()) >= threshold).astype(int)


@policy("ec50_cutoff", applies_to="continuous", default_threshold=100e-6,
        doc="EC50 <= threshold molar counts as active. Default 100 uM is M2OR's own "
            "screening concentration ceiling. NaN EC50 (no fit) scores 0.")
def ec50_cutoff(values: pd.Series, threshold=100e-6) -> np.ndarray:
    v = pd.to_numeric(values, errors="coerce").to_numpy()
    return np.where(np.isnan(v), 0, (v <= threshold)).astype(int)


@policy("percentile", applies_to="continuous", default_threshold=0.90,
        doc="The top (1 - threshold) of values within each target are active. Fixes "
            "the active rate per target, which removes the promiscuity signal from the "
            "labels: a conservative control policy, not a default.")
def percentile(values: pd.Series, threshold=0.90, groups: pd.Series | None = None) -> np.ndarray:
    v = pd.to_numeric(values, errors="coerce")
    if groups is None:
        return (v >= v.quantile(threshold)).to_numpy().astype(int)
    out = np.zeros(len(v), dtype=int)
    for _, idx in v.groupby(groups).groups.items():
        g = v.loc[idx]
        out[np.asarray(v.index.get_indexer(idx))] = (g >= g.quantile(threshold)).astype(int)
    return out


def apply(name: str, values: pd.Series, threshold=None, groups=None) -> np.ndarray:
    if name not in POLICIES:
        raise KeyError(f"unknown label policy {name!r}; have {sorted(POLICIES)}")
    spec = POLICIES[name]
    thr = spec["default_threshold"] if threshold is None else threshold
    fn = spec["fn"]
    if name == "percentile":
        return fn(values, thr, groups)
    return fn(values, thr) if thr is not None else fn(values)


def sweep(name: str, values: pd.Series, thresholds) -> pd.DataFrame:
    """Active rate at each threshold. Run it before quoting a number."""
    rows = []
    for t in thresholds:
        y = apply(name, values, t)
        rows.append(dict(policy=name, threshold=t, active_rate=float(y.mean()),
                         n_active=int(y.sum()), n=len(y)))
    return pd.DataFrame(rows)
