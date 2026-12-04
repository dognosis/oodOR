"""The arms. Every one of them is fit on one fold's training pairs and nothing else.

THREE TIERS, and a result is only readable if all three are present on the same folds:

  FLOORS      deliberately blind to one input. If an arm cannot beat the floor that
              ignores the receptor, the arm is not using the receptor.
  CLASSICAL   SVM / RF / gradient boosting over ECFP (+ ESM). Minutes per fold.
              Lalis et al. 2024 quote SVM at 0.88 on M2OR; that number is the field's
              reference point and it has never been measured on a leak-free split.
  DEEP        MolOR, Hladis, LORAX. GPU retrain per fold -- see models_deep.py.

CONTROLS are floors with teeth. `random_tag` gives the model a receptor vector that
carries no chemistry but has the same width and the same per-cluster resolution a real
encoding has. The headline quantity for any receptor-aware arm is
(arm - random_tag), not (arm - chance): it isolates what the SEQUENCE buys once
receptor IDENTITY is already available.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from . import features as F
from .core import Dataset, Model, model

_CACHE: dict = {}


def _mol_feats(ds: Dataset, kind: str, ctx: dict | None = None,
               width: int | None = None) -> pd.DataFrame:
    ids = sorted(set(ds.pairs.mol_id))
    if kind == "random_tag":
        # The MOLECULE-side mirror of the receptor random_tag, and it exists for the
        # same reason. (ecfp arm - this) is what the molecule's STRUCTURE buys once its
        # IDENTITY is already available. Without it the ablation is one-sided: every
        # committed arm hands the model a real fingerprint and tags only the receptor,
        # so "the receptor is memorised" could not be checked against "and the molecule
        # is too". Drawn per molecule CLUSTER, matching the receptor control's
        # resolution, which also means it degenerates to a fresh unseen vector on a
        # molecule-cold fold -- the same informative degeneracy random_tag has on
        # target_cold, not a defect.
        ctx = ctx or {}
        cl = ctx.get("entity_clusters", {}).get("molecule")
        groups = (pd.Series(cl).reindex(ids) if cl is not None
                  else pd.Series(range(len(ids)), index=ids))
        rng = np.random.default_rng(ctx.get("mol_tag_seed", ctx.get("tag_seed", 0)))
        w = width if width is not None else ctx.get("tag_width", 128)
        uniq = {c: rng.normal(size=w) for c in groups.unique()}
        return pd.DataFrame([uniq[c] for c in groups], index=ids)
    key = (ds.name, ds.fingerprint(), "mol", kind)
    if key not in _CACHE:
        ents = ds.molecules.drop_duplicates("mol_id").set_index("mol_id")
        ents = ents.loc[ids]
        X = F.ecfp(ents.smiles.tolist()) if kind == "ecfp" else F.physchem(ents.smiles.tolist())
        _CACHE[key] = pd.DataFrame(X, index=ents.index)
    return _CACHE[key]


def _target_feats(ds: Dataset, kind: str, ctx: dict, width: int | None = None) -> pd.DataFrame:
    ids = sorted(set(ds.pairs.target_id))
    if kind == "grantham":
        key = (ds.name, ds.fingerprint(), "tgt", "grantham")
        if key not in _CACHE:
            ents = ds.targets.drop_duplicates("target_id").set_index("target_id").loc[ids]
            _CACHE[key] = F.grantham(ids, ents.sequence.astype(str).tolist())
        return _CACHE[key]
    if kind == "shuffled_grantham":
        # The PRINCIPLED control for grantham. Keep the real table -- same rows, same
        # value distribution, same column correlations -- and permute only WHICH receptor
        # owns which row. The single thing destroyed is the correspondence between a
        # receptor and its own pocket, so (grantham - this) is exactly "does it matter
        # that each receptor gets ITS OWN chemistry". A Gaussian tag cannot answer that,
        # because it also changes the distribution; that is what random_tag is for.
        G = _target_feats(ds, "grantham", ctx)
        rng = np.random.default_rng(ctx.get("shuffle_seed", 0))
        return pd.DataFrame(G.to_numpy()[rng.permutation(len(G))],
                            index=G.index, columns=G.columns)
    if kind == "esm":
        key = (ds.name, ds.fingerprint(), "tgt", "esm")
        if key not in _CACHE:
            ents = ds.targets.drop_duplicates("target_id").set_index("target_id").loc[ids]
            _CACHE[key] = pd.DataFrame(F.esm_mean(ids, ents.sequence.tolist()), index=ids)
        return _CACHE[key]
    if kind == "random_tag":
        # one draw per CLUSTER, so the control's resolution matches a real encoding's.
        cl = ctx.get("entity_clusters", {}).get("target")
        groups = (pd.Series(cl).reindex(ids) if cl is not None
                  else pd.Series(range(len(ids)), index=ids))
        rng = np.random.default_rng(ctx.get("tag_seed", 0))
        w = width if width is not None else ctx.get("tag_width", 128)
        uniq = {c: rng.normal(size=w) for c in groups.unique()}
        return pd.DataFrame([uniq[c] for c in groups], index=ids)
    raise KeyError(kind)


def _stack(ds, pairs, mol_kind, tgt_kind, ctx):
    M = _mol_feats(ds, mol_kind, ctx)
    X = [M.loc[pairs.mol_id].to_numpy()]
    if tgt_kind:
        T = _target_feats(ds, tgt_kind, ctx)
        X.append(T.loc[pairs.target_id].to_numpy())
    return np.column_stack(X)


# ------------------------------------------------------------------ floors
@model("molecule_marginal")
class MoleculeMarginal(Model):
    """Each odorant's training hit rate. Knows nothing about the receptor.
    This is the floor a receptor-cold arm has to clear to have used the receptor."""
    kind = "lookup"

    def fit(self, ds, train, ctx):
        self.rate = train.groupby("mol_id").y.mean()
        self.prior = float(train.y.mean())
        return self

    def predict(self, ds, test, ctx):
        return test.mol_id.map(self.rate).fillna(self.prior).to_numpy()


@model("target_marginal")
class TargetMarginal(Model):
    """Each receptor's training hit rate. Knows nothing about the odorant. On a
    target-cold fold it has nothing to look up and falls back to the prior, scoring
    AUC 0.5 by construction -- that degeneracy is informative, not a bug."""
    kind = "lookup"

    def fit(self, ds, train, ctx):
        self.rate = train.groupby("target_id").y.mean()
        self.prior = float(train.y.mean())
        return self

    def predict(self, ds, test, ctx):
        return test.target_id.map(self.rate).fillna(self.prior).to_numpy()


@model("marginal_product")
class MarginalProduct(Model):
    """Lalis et al. 2024's baseline: P(m activates r) ~ B_m * B_r, the product of the
    two broadness terms. Reimplemented with both terms estimated on TRAINING PAIRS
    ONLY. The paper estimates them on an aggregation table that contains its own test
    pairs with no exclusion stated, so their 0.72 is in-sample; this is the
    out-of-sample version of the same model."""
    kind = "lookup"

    def fit(self, ds, train, ctx):
        self.bm = train.groupby("mol_id").y.mean()
        self.bt = train.groupby("target_id").y.mean()
        self.prior = float(train.y.mean())
        return self

    def predict(self, ds, test, ctx):
        return (test.mol_id.map(self.bm).fillna(self.prior).to_numpy()
                * test.target_id.map(self.bt).fillna(self.prior).to_numpy())


class _Sk(Model):
    """Shared sklearn arm.

    Dimensionality reduction happens at the ENTITY level, not the pair level. M2OR has
    46,563 pairs over 596 unique molecules, so reducing the pair matrix refits the same
    596 fingerprints ~60x per fold -- 379s where 20s does the identical job. The SVD is
    fit on the TRAINING molecules only, so a molecule-cold fold stays honest: held-out
    structures never touch the basis.
    """

    estimator = None
    mol_kind = "ecfp"
    tgt_kind = None
    svd = 0

    def _reduce(self, ds, train, ctx):
        M = _mol_feats(ds, self.mol_kind, ctx, width=self.mol_tag_width)
        if not self.svd or self.mol_kind == "random_tag":
            # A tag is already dense and low-dimensional, and projecting it through a
            # basis fit on TRAINING molecules would blur the identity it exists to
            # carry. Reducing it would quietly weaken the control.
            return M
        seen = sorted(set(train.mol_id))
        k = min(self.svd, len(seen) - 1, M.shape[1] - 1)
        if k < 2:
            return M
        self.red = TruncatedSVD(n_components=k, random_state=0).fit(M.loc[seen].to_numpy())
        return pd.DataFrame(self.red.transform(M.to_numpy()), index=M.index)

    tag_width = None       # set on a control to match the width of the arm it controls
    mol_tag_width = None   # same, for a molecule-identity control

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


@model("physchem_lr")
class PhyschemLR(_Sk):
    """7 RDKit descriptors -> logistic regression. Identical to global_physchem in
    molOR/runs/receptor_blind_on_molor_pairs.py, so numbers carry across."""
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
    estimator = staticmethod(lambda: HistGradientBoostingClassifier(random_state=0))
    svd = 256   # HGB over 2048 sparse bits is slow and no better; SVD first.


@model("ecfp_svm")
class EcfpSVM(_Sk):
    """Lalis quote SVM at 0.88 on M2OR. RBF SVC is O(n^2) and will not finish on 40k
    pairs, so this is a linear SVM on an SVD of the fingerprint. Say 'linear SVM' when
    reporting it; it is not a drop-in for their number, it is a tractable stand-in."""
    # dual="auto" needs sklearn>=1.3; the env that can run MolOR is pinned to 1.2.2.
    # n_samples (~45k) >> n_features (256 after SVD), so the primal is the right
    # solver here anyway -- dual=False is the correct setting, not just the compatible one.
    estimator = staticmethod(lambda: LinearSVC(C=0.1, max_iter=5000, dual=False))
    svd = 256


@model("ecfp_esm_hgb")
class EcfpEsmHGB(_Sk):
    """The strongest cheap pair model: chemistry + protein language model."""
    tgt_kind = "esm"
    estimator = staticmethod(lambda: HistGradientBoostingClassifier(random_state=0))
    svd = 256
    target_feature_source = "sequence"


@model("ecfp_randomtag_hgb")
class EcfpTagHGB(_Sk):
    """IDENTITY control: a 128-column per-cluster tag, no chemistry in the receptor
    vector. (any receptor-aware arm - this) is what the receptor's CHEMISTRY buys once
    its IDENTITY is already available.

    This is NOT width-matched to ESM, which is 1280-d -- use ecfp_esmtag_hgb for that.
    Kept at 128 because every committed result ran it at this width; changing it would
    silently make one arm name mean two different things across result files.
    """
    tgt_kind = "random_tag"
    tag_width = 128
    estimator = staticmethod(lambda: HistGradientBoostingClassifier(random_state=0))
    svd = 256
    target_feature_source = "identity"


@model("moltag_hgb")
class MolTagHGB(_Sk):
    """MOLECULE IDENTITY control for ecfp_hgb. A 128-column per-molecule-cluster tag
    and nothing else: no fingerprint, no receptor.

    (ecfp_hgb - this) is what the molecule's STRUCTURE buys once its IDENTITY is
    already available -- the exact mirror of what ecfp_randomtag_hgb measures on the
    receptor axis. Reported together they say whether EITHER axis of M2OR is being
    read as chemistry or merely looked up.
    """
    mol_kind = "random_tag"
    mol_tag_width = 128
    estimator = staticmethod(lambda: HistGradientBoostingClassifier(random_state=0))


@model("moltag_randomtag_hgb")
class MolTagTagHGB(_Sk):
    """BOTH axes as identity tags. Zero chemistry anywhere in the input.

    The headline control for the whole benchmark. If this matches ecfp_randomtag_hgb
    on the random cell, then nothing a pair model scores there is chemistry -- both
    sides are lookup, and the random-split numbers in this literature are measuring
    memorisation on both axes at once, not one.
    """
    mol_kind = "random_tag"
    mol_tag_width = 128
    tgt_kind = "random_tag"
    tag_width = 128
    estimator = staticmethod(lambda: HistGradientBoostingClassifier(random_state=0))
    target_feature_source = "identity"


@model("ecfp_esmtag_hgb")
class EcfpEsmTagHGB(_Sk):
    """WIDTH-MATCHED control for ecfp_esm_hgb: 1280 random columns per cluster.

    ESM mean-pools to 1280 dimensions. A 128-column control hands the two arms a 10x
    capacity difference, so any ESM win would be partly a win for having more columns.
    This is the control whose difference from ecfp_esm_hgb is attributable to sequence.
    """
    tgt_kind = "random_tag"
    tag_width = 1280
    estimator = staticmethod(lambda: HistGradientBoostingClassifier(random_state=0))
    svd = 256
    target_feature_source = "identity"


@model("ecfp_grantham_hgb")
class EcfpGranthamHGB(_Sk):
    """Chemistry + per-position pocket chemistry (58 residues x 3 properties).

    The receptor-aware arm the earlier work used. Its two controls below are what make
    it interpretable: random_tag says what receptor IDENTITY alone buys, shuffled says
    what the receptor-to-pocket CORRESPONDENCE buys. Quoting grantham's absolute AUC
    without both is how a 0.0045 difference became a claim once already.
    """
    tgt_kind = "grantham"
    estimator = staticmethod(lambda: HistGradientBoostingClassifier(random_state=0))
    svd = 256
    target_feature_source = "sequence"


@model("ecfp_granthamtag_hgb")
class EcfpGranthamTagHGB(_Sk):
    """Width-matched random-tag control for ecfp_grantham_hgb.

    WIDTH MATTERS. The default tag is 128 columns; grantham is 174. An unmatched
    control hands the two arms different capacity and the comparison stops being about
    sequence. Draws are per CLUSTER, not per receptor, for the same reason -- a
    per-receptor tag gave 892 distinct vectors against grantham's 426, a 2.1x unfair
    advantage, which is the bug this resolution rule exists to prevent.
    """
    tgt_kind = "random_tag"
    tag_width = 174
    estimator = staticmethod(lambda: HistGradientBoostingClassifier(random_state=0))
    svd = 256
    target_feature_source = "identity"


@model("ecfp_shuffled_grantham_hgb")
class EcfpShuffledGranthamHGB(_Sk):
    """Correspondence control: the real grantham table, permuted across receptors."""
    tgt_kind = "shuffled_grantham"
    estimator = staticmethod(lambda: HistGradientBoostingClassifier(random_state=0))
    svd = 256
    target_feature_source = "sequence"


# Chemistry-free: no SMILES, no sequence, only observed rates. These are the floors a
# margin is quoted against (run.pick_floor picks the strongest one per cell).
MARGINALS = ["molecule_marginal", "target_marginal", "marginal_product"]
# physchem_lr reads descriptors, so it is a cheap MODEL, not a floor. It stays in the
# default arm list because it is a useful baseline, but it is never the denominator.
FLOORS = MARGINALS + ["physchem_lr"]
CLASSICAL = ["ecfp_lr", "ecfp_rf", "ecfp_hgb", "ecfp_svm"]
# Arms that read the receptor. Each real encoding is paired with its controls; none of
# them should ever be reported alone.
PAIR = ["ecfp_esm_hgb", "ecfp_esmtag_hgb", "ecfp_randomtag_hgb",
        "ecfp_grantham_hgb", "ecfp_granthamtag_hgb", "ecfp_shuffled_grantham_hgb"]
SEQUENCE_ARMS = ["ecfp_esm_hgb", "ecfp_grantham_hgb"]
# The molecule-axis mirror. ecfp_hgb and ecfp_randomtag_hgb are the arms these control;
# all four must be read on the same folds or neither difference means anything.
MOLECULE_CONTROLS = ["moltag_hgb", "moltag_randomtag_hgb"]
IDENTITY_ABLATION = ["ecfp_hgb", "moltag_hgb",
                     "ecfp_randomtag_hgb", "moltag_randomtag_hgb"]
CONTROLS = ["ecfp_randomtag_hgb", "ecfp_esmtag_hgb", "ecfp_granthamtag_hgb",
            "ecfp_shuffled_grantham_hgb"]
# Each sequence arm and the control it must be read against. Width-matched, per-cluster.
CONTROL_FOR = {"ecfp_esm_hgb": "ecfp_esmtag_hgb",
               "ecfp_grantham_hgb": "ecfp_granthamtag_hgb"}
