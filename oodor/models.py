"""The arms. Each is fit on one fold's training pairs and nothing else.

Three tiers, which are only readable together on the same folds:

  Floors     deliberately blind to one input. An arm that cannot beat the floor blind to
             the receptor is not using the receptor.
  Classical  linear, forest, boosting and SVM models over ECFP fingerprints.
  Controls   floors with teeth. A random tag gives a model an identity vector of the right
             width and per-cluster resolution but no chemistry, so
             (arm - control) isolates what the encoding buys once identity is available.

`marginal_product` is the baseline of Lalis et al. 2024 (P(m activates r) ~ B_m * B_r),
with both broadness terms estimated on training pairs only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from . import features as F
from .core import Dataset, Model, model

_CACHE: dict = {}


def _tags(ids, clusters, seed: int, width: int) -> pd.DataFrame:
    """One Gaussian vector per cluster, shared by every entity in it."""
    groups = (pd.Series(clusters).reindex(ids) if clusters is not None
              else pd.Series(range(len(ids)), index=ids))
    rng = np.random.default_rng(seed)
    per_cluster = {c: rng.normal(size=width) for c in groups.unique()}
    return pd.DataFrame([per_cluster[c] for c in groups], index=ids)


def _mol_feats(ds: Dataset, kind: str, ctx: dict | None = None,
               width: int | None = None) -> pd.DataFrame:
    ids = sorted(set(ds.pairs.mol_id))
    if kind == "random_tag":
        # Molecule-side mirror of the receptor tag: (ecfp arm - this) is what a
        # molecule's structure buys once its identity is available. Drawn per cluster.
        ctx = ctx or {}
        return _tags(ids, ctx.get("entity_clusters", {}).get("molecule"),
                     seed=ctx.get("mol_tag_seed", ctx.get("tag_seed", 0)),
                     width=width if width is not None else ctx.get("tag_width", 128))
    key = (ds.name, ds.fingerprint(), "mol", kind)
    if key not in _CACHE:
        ents = ds.molecules.drop_duplicates("mol_id").set_index("mol_id").loc[ids]
        smiles = ents.smiles.tolist()
        _CACHE[key] = pd.DataFrame(F.ecfp(smiles) if kind == "ecfp" else F.physchem(smiles),
                                   index=ents.index)
    return _CACHE[key]


def _target_feats(ds: Dataset, kind: str, ctx: dict, width: int | None = None) -> pd.DataFrame:
    ids = sorted(set(ds.pairs.target_id))
    if kind == "random_tag":
        return _tags(ids, ctx.get("entity_clusters", {}).get("target"),
                     seed=ctx.get("tag_seed", 0),
                     width=width if width is not None else ctx.get("tag_width", 128))
    raise KeyError(kind)


# ------------------------------------------------------------------ floors
@model("molecule_marginal")
class MoleculeMarginal(Model):
    """Each odorant's training hit rate. Knows nothing about the receptor.

    This is the floor a receptor-cold arm has to clear to have used the receptor.
    """
    kind = "lookup"

    def fit(self, ds, train, ctx):
        self.rate = train.groupby("mol_id").y.mean()
        self.prior = float(train.y.mean())
        return self

    def predict(self, ds, test, ctx):
        return test.mol_id.map(self.rate).fillna(self.prior).to_numpy()


@model("target_marginal")
class TargetMarginal(Model):
    """Each receptor's training hit rate. Knows nothing about the odorant.

    On a target-cold fold there is nothing to look up and it falls back to the prior,
    scoring AUC 0.5 by construction.
    """
    kind = "lookup"

    def fit(self, ds, train, ctx):
        self.rate = train.groupby("target_id").y.mean()
        self.prior = float(train.y.mean())
        return self

    def predict(self, ds, test, ctx):
        return test.target_id.map(self.rate).fillna(self.prior).to_numpy()


@model("marginal_product")
class MarginalProduct(Model):
    """P(m activates r) ~ B_m * B_r: the product of the molecule's and the receptor's
    training hit rates (Lalis et al. 2024), estimated on training pairs only."""
    kind = "lookup"

    def fit(self, ds, train, ctx):
        self.bm = train.groupby("mol_id").y.mean()
        self.bt = train.groupby("target_id").y.mean()
        self.prior = float(train.y.mean())
        return self

    def predict(self, ds, test, ctx):
        return (test.mol_id.map(self.bm).fillna(self.prior).to_numpy()
                * test.target_id.map(self.bt).fillna(self.prior).to_numpy())


# ------------------------------------------------------------------ sklearn arms
class _Sk(Model):
    """Shared scikit-learn arm: molecule features (+ optional target tag) -> estimator.

    Dimensionality reduction is done per entity, not per pair. M2OR has 46,563 pairs
    over 596 molecules, so reducing the pair matrix would refit the same 596
    fingerprints about 60 times. The SVD is fit on training molecules only, so
    held-out structures never touch the basis.
    """

    estimator = None
    mol_kind = "ecfp"
    tgt_kind = None
    svd = 0                # SVD components applied to the molecule features (0 = none)
    tag_width = None       # width of a target tag; set on a control to match its arm
    mol_tag_width = None   # same, for a molecule tag

    def _reduce(self, ds, train, ctx):
        M = _mol_feats(ds, self.mol_kind, ctx, width=self.mol_tag_width)
        if not self.svd or self.mol_kind == "random_tag":
            # A tag is dense and low-dimensional; projecting it would blur the identity
            # it exists to carry and quietly weaken the control.
            return M
        seen = sorted(set(train.mol_id))
        k = min(self.svd, len(seen) - 1, M.shape[1] - 1)
        if k < 2:
            return M
        self.red = TruncatedSVD(n_components=k, random_state=0).fit(M.loc[seen].to_numpy())
        return pd.DataFrame(self.red.transform(M.to_numpy()), index=M.index)

    def _X(self, ds, pairs, ctx):
        X = [self.M.loc[pairs.mol_id].to_numpy()]
        if self.tgt_kind:
            T = _target_feats(ds, self.tgt_kind, ctx, width=self.tag_width)
            X.append(T.loc[pairs.target_id].to_numpy())
        return np.column_stack(X)

    def fit(self, ds, train, ctx):
        self.M = self._reduce(ds, train, ctx)
        self.pipe = make_pipeline(StandardScaler(), self.estimator())
        self.pipe.fit(self._X(ds, train, ctx), train.y.to_numpy())
        return self

    def predict(self, ds, test, ctx):
        X = self._X(ds, test, ctx)
        if hasattr(self.pipe, "predict_proba"):
            return self.pipe.predict_proba(X)[:, 1]
        return self.pipe.decision_function(X)


def _hgb():
    return HistGradientBoostingClassifier(random_state=0)


@model("physchem_lr")
class PhyschemLR(_Sk):
    """Seven RDKit descriptors -> logistic regression. A cheap model, not a floor."""
    mol_kind = "physchem"
    estimator = staticmethod(lambda: LogisticRegression(max_iter=2000))


@model("ecfp_lr")
class EcfpLR(_Sk):
    estimator = staticmethod(lambda: LogisticRegression(max_iter=3000))


@model("ecfp_rf")
class EcfpRF(_Sk):
    estimator = staticmethod(lambda: RandomForestClassifier(
        n_estimators=300, n_jobs=-1, random_state=0, min_samples_leaf=2))


@model("ecfp_hgb")
class EcfpHGB(_Sk):
    estimator = staticmethod(_hgb)
    svd = 256   # boosting over 2048 sparse bits is slow and no better; SVD first


@model("ecfp_svm")
class EcfpSVM(_Sk):
    """A linear SVM on an SVD of the fingerprint.

    An RBF SVC is O(n^2) and does not finish on tens of thousands of pairs, so this is a
    tractable stand-in, not a drop-in for published kernel-SVM numbers. With far more
    samples than features the primal solver (dual=False) is the right one.
    """
    estimator = staticmethod(lambda: LinearSVC(C=0.1, max_iter=5000, dual=False))
    svd = 256


# ------------------------------------------------------------------ identity controls
@model("ecfp_randomtag_hgb")
class EcfpTagHGB(_Sk):
    """Receptor identity control: ECFP plus a 128-column per-cluster receptor tag with no
    chemistry in it. (any receptor-aware arm - this) is what the receptor's chemistry
    buys once its identity is already available."""
    tgt_kind = "random_tag"
    tag_width = 128
    estimator = staticmethod(_hgb)
    svd = 256
    target_feature_source = "identity"


@model("moltag_hgb")
class MolTagHGB(_Sk):
    """Molecule identity control: a per-molecule-cluster tag and nothing else.

    (ecfp_hgb - this) is what a molecule's structure buys once its identity is known,
    the mirror of what ecfp_randomtag_hgb measures on the receptor axis.
    """
    mol_kind = "random_tag"
    mol_tag_width = 128
    estimator = staticmethod(_hgb)


@model("moltag_randomtag_hgb")
class MolTagTagHGB(_Sk):
    """Both axes as identity tags, with no chemistry anywhere in the input.

    If this matches ecfp_randomtag_hgb on the random cell, nothing a pair model scores
    there is chemistry: both sides are lookup.
    """
    mol_kind = "random_tag"
    mol_tag_width = 128
    tgt_kind = "random_tag"
    tag_width = 128
    estimator = staticmethod(_hgb)
    target_feature_source = "identity"


# Chemistry-free: no SMILES, no sequence, only observed rates. A margin is quoted
# against the strongest of these in the cell (run.pick_floor).
MARGINALS = ["molecule_marginal", "target_marginal", "marginal_product"]
# physchem_lr reads descriptors, so it is a cheap model and never the denominator.
FLOORS = MARGINALS + ["physchem_lr"]
CLASSICAL = ["ecfp_lr", "ecfp_rf", "ecfp_hgb", "ecfp_svm"]
CONTROLS = ["ecfp_randomtag_hgb", "moltag_hgb", "moltag_randomtag_hgb"]
# Read these four together, on the same folds, to ask whether either axis is being read
# as chemistry or merely looked up.
IDENTITY_ABLATION = ["ecfp_hgb", "moltag_hgb", "ecfp_randomtag_hgb", "moltag_randomtag_hgb"]
