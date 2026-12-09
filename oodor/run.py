"""The runner: one fold loop, every arm scored on the same held pairs.

Every result row carries the dataset fingerprint, label policy, split cutoff and linkage,
fold id and source commit, because an AUC without its split is not a number.

    oodor run --dataset m2or --cell target_cold
    oodor run --dataset m2or --cell grid --frozen        # use the shipped splits
    oodor run --dataset gslf --cell molecule_cold --max-folds 10
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import freeze, metrics, models as M, splits
from .core import MODELS, Dataset, source_commit
from .datasets import load


def _context(ds: Dataset, cell: str, kw: dict) -> dict:
    """Entity cluster assignments, so control arms can match a real encoding's resolution.
    Computed once per run, not once per fold."""
    ctx = {"entity_clusters": {}, "cell": cell}
    try:
        ctx["entity_clusters"]["molecule"] = splits.entity_clusters(
            ds, "molecule", kw.get("mol_cutoff", kw.get("cutoff", splits.MOL_CUTOFF)))
    except Exception as e:
        ctx["entity_clusters"]["molecule"] = None
        print(f"  (molecule clusters unavailable: {e})")
    if ds.supports_target_cold:
        try:
            ctx["entity_clusters"]["target"] = splits.entity_clusters(
                ds, "target", kw.get("seq_cutoff", kw.get("cutoff", splits.SEQ_CUTOFF)))
        except Exception as e:
            ctx["entity_clusters"]["target"] = None
            print(f"  (target clusters unavailable: {e})")
    return ctx


def arm_is_defined(cls, ds: Dataset) -> bool:
    """Whether an arm is defined on this dataset at all, as opposed to merely weak.

    Only a sequence-derived target encoding is undefined for a perceptual target: the
    word "fruity" has no residues to read. An identity tag needs only that the target was
    seen in training, which holds in every cell a percept dataset defines, so tag
    controls stay in and keep their job as floors.

    A skipped arm is reported, never silent: an arm missing from a results table because
    it was undefined must not look like one that was never tried.
    """
    return not (cls.target_feature_source == "sequence"
                and ds.target_kind not in ("receptor", "osn"))


def run(ds: Dataset, cell: str, model_names=None, with_ci=False, audit=True,
        frozen=None, **split_kw) -> pd.DataFrame:
    """Score every arm on one cell of the grid.

    frozen  directory of frozen splits (see freeze.py). When given, folds are loaded and
            checksum-verified from it instead of being rebuilt, and split_kw other than
            max_folds is ignored.
    audit   recompute the leak guarantee on every fold. On by default: it slices the
            cached similarity matrix, so it costs almost nothing.
    """
    model_names = model_names or (M.FLOORS + M.CLASSICAL)
    if frozen is not None:
        folds = freeze.load_frozen(ds, frozen, cell)
        if split_kw.get("max_folds"):
            folds = folds[:split_kw["max_folds"]]
    else:
        folds = splits.build(ds, cell, **split_kw)
    if not folds:
        print(f"  no scoreable folds for {ds.name} / {cell}")
        return pd.DataFrame()
    ctx = _context(ds, cell, split_kw)
    commit, stamp = source_commit(), time.strftime("%Y-%m-%dT%H:%M:%S")
    rows = []
    for i, fold in enumerate(folds, 1):
        train = ds.pairs.iloc[fold.train]
        test = ds.pairs.iloc[fold.test].reset_index(drop=True)
        desc = fold.describe(ds)
        if audit:
            for ax, cut in (("molecule", split_kw.get("mol_cutoff", splits.MOL_CUTOFF)),
                            ("target", split_kw.get("seq_cutoff", splits.SEQ_CUTOFF))):
                if ax == "target" and not ds.supports_target_cold:
                    continue
                desc.update(splits.audit(ds, fold, ax, cut))
        print(f"[{i}/{len(folds)}] {fold.fold_id}: train {len(train)} test {len(test)} "
              f"({desc['n_test_actives']} active)", flush=True)
        for name in model_names:
            cls = MODELS.get(name)
            if cls is None:
                print(f"    SKIP {name}: not registered")
                continue
            if not arm_is_defined(cls, ds):
                print(f"    SKIP {name}: needs a sequence-derived target "
                      f"representation, {ds.name} targets are {ds.target_kind}s")
                continue
            t0 = time.time()
            try:
                m = cls().fit(ds, train, ctx)
                s = np.asarray(m.predict(ds, test, ctx), dtype=float)
                r = metrics.score(test, s, with_ci=with_ci)
                r["status"] = "ok"
            except Exception as e:
                r = dict(status=f"FAILED: {type(e).__name__}: {e}")
                print(f"    {name}: {r['status']}", flush=True)
            r.update(model=name, model_kind=cls.kind, fit_seconds=round(time.time() - t0, 2),
                     dataset=ds.name, dataset_fingerprint=ds.fingerprint(),
                     label_policy=ds.label_policy, target_kind=ds.target_kind,
                     git_commit=commit, run_at=stamp, **desc)
            rows.append(r)
            if r["status"] == "ok":
                sp = r.get("tier_spread")
                tx = "" if sp is None or (isinstance(sp, float) and np.isnan(sp)) \
                    else f"  tier[{r['tier_min_auc']:.2f}-{r['tier_max_auc']:.2f}]"
                print(f"    {name:<24} pooled {r['pooled_auc']:.3f}  "
                      f"within {r['within_target_auc']:.3f}{tx}  ({r['fit_seconds']}s)",
                      flush=True)
    return pd.DataFrame(rows)


MARGINAL_FLOORS = ("molecule_marginal", "target_marginal", "marginal_product")


# Above this, assay-tier identity alone separates actives from inactives well enough that
# a fold's pooled AUC is partly scoring which assay a row came from. 0.70 is a judgement
# (roughly where the tier oracle stops being near-chance), reported in every summary row
# so a reader can disagree with it in the open.
TIER_CONFOUND_CUTOFF = 0.70


def pick_floor(ok: pd.DataFrame) -> str | None:
    """The strongest chemistry-free floor present, by mean pooled AUC.

    Chosen per cell, because a marginal is degenerate in the cell that holds its own axis
    out: molecule_marginal is exactly 0.500 on molecule_cold (held molecules were never
    seen, so it emits a constant) and target_marginal is exactly 0.500 on target_cold. A
    margin against a degenerate floor would mean "beats a coin". In both_cold every
    marginal is degenerate and the floor is 0.500, which is true of that cell.

    physchem_lr is not eligible: it reads molecular descriptors, so it is a cheap model,
    not a floor.
    """
    m = ok[ok.model.isin(MARGINAL_FLOORS)].groupby("model").pooled_auc.mean()
    return None if m.empty else str(m.idxmax())


def summarise(per_fold: pd.DataFrame, floor: str | None = None) -> pd.DataFrame:
    """Mean per arm over the common fold set, plus the paired margin against the floor.

    `floor=None` selects the strongest chemistry-free floor for the cell (pick_floor);
    every row names the floor it was measured against.

    Means are taken over the folds where every arm reported. An arm can go missing from a
    fold (a solver failure, or NaN where a fold has one class); averaging each arm over
    whatever folds it survived would put arms on different test sets. `n_folds_own`
    records how many folds each arm managed alone, so an arm that drops folds is visible.
    """
    ok = per_fold[per_fold.status == "ok"]
    if ok.empty:
        return pd.DataFrame()
    piv = ok.pivot_table(index="fold_id", columns="model", values="pooled_auc")
    common = piv.dropna(axis=0, how="any").index
    own = ok.groupby("model").fold_id.nunique().rename("n_folds_own")
    if len(common) < piv.shape[0]:
        lost = piv.shape[0] - len(common)
        print(f"  NOTE: {lost} of {piv.shape[0]} folds dropped from the comparison -- "
              f"at least one arm did not report there. Means use the {len(common)} "
              f"folds common to all arms.")
    ok = ok[ok.fold_id.isin(common)]
    if floor is None:
        floor = pick_floor(ok)
        if floor is None:
            print("  NOTE: no marginal floor in these results; margins omitted.")
    if floor is not None:
        fm = ok[ok.model == floor].pooled_auc.mean()
        print(f"  FLOOR: {floor} ({fm:.4f} pooled) -- strongest chemistry-free "
              f"baseline in this cell. Margins below are against it."
              + ("  It is degenerate here (0.500): every marginal is blind in this "
                 "cell, so the margin is a distance from chance, not from a baseline "
                 "that knows anything." if abs(fm - 0.5) < 1e-9 else ""))
    spec = dict(n_folds=("fold_id", "nunique"), pooled_auc=("pooled_auc", "mean"),
                within_target_auc=("within_target_auc", "mean"), auprc=("auprc", "mean"),
                seconds=("fit_seconds", "sum"))
    for c in ("tier_min_auc", "tier_spread"):
        if c in ok.columns:
            spec[c] = (c, "mean")
    agg = ok.groupby("model").agg(**spec).reset_index().merge(own, on="model")
    # The tier confound ships as columns on every row, so a summary read months later
    # still says how many folds were partly scoring assay identity.
    clean_folds = None
    if "tier_oracle_auc" in ok.columns:
        per = ok.drop_duplicates("fold_id")[["fold_id", "tier_oracle_auc"]]
        orc = per.tier_oracle_auc.dropna()
        bad = per[per.tier_oracle_auc.notna()
                  & (per.tier_oracle_auc > TIER_CONFOUND_CUTOFF)].fold_id
        clean_folds = set(per.fold_id) - set(bad)
        if len(orc):
            print(f"  TIER CONFOUND: mean oracle AUC of assay-tier identity alone = "
                  f"{orc.mean():.3f} over {len(orc)} folds; {len(bad)} fold(s) above "
                  f"{TIER_CONFOUND_CUTOFF:.2f}. On those folds pooled AUC partly scores "
                  f"which assay a row came from, which no arm can see. pooled_auc_clean "
                  f"and margin_clean below exclude them; margin itself is fold-paired "
                  f"and therefore already confound-robust.")

    deltas, deltas_clean = [], []
    for arm in agg.model:
        try:
            deltas.append(metrics.paired_delta(ok, arm, floor))
        except Exception:
            deltas.append(dict(arm=arm))
        if clean_folds:
            try:
                r = metrics.paired_delta(ok[ok.fold_id.isin(clean_folds)], arm, floor)
                deltas_clean.append(dict(model=arm, margin_clean=r.get("margin"),
                                         significant_clean=r.get("significant")))
            except Exception:
                deltas_clean.append(dict(model=arm))
    d = pd.DataFrame(deltas).rename(columns={"arm": "model"})
    cols = [c for c in ("model", "margin", "ci_lo", "ci_hi", "folds_won", "significant")
            if c in d.columns]
    out = agg.merge(d[cols], on="model", how="left")

    if clean_folds is not None:
        cl = ok[ok.fold_id.isin(clean_folds)]
        per_arm = (cl.groupby("model")
                     .agg(pooled_auc_clean=("pooled_auc", "mean"),
                          n_folds_clean=("fold_id", "nunique")).reset_index())
        out = out.merge(per_arm, on="model", how="left")
        if deltas_clean:
            out = out.merge(pd.DataFrame(deltas_clean), on="model", how="left")
        out["n_folds_tier_confounded"] = len(ok.fold_id.unique()) - len(clean_folds)
        out["tier_oracle_mean"] = float(orc.mean()) if len(orc) else float("nan")
        out["tier_confound_cutoff"] = TIER_CONFOUND_CUTOFF

    # Sorted by margin, the reportable quantity. Over the common fold set it orders arms
    # exactly as pooled_auc does; margin_clean / pooled_auc_clean sit beside it for the
    # tier-confound check.
    key = "margin" if "margin" in out.columns else "pooled_auc"
    out = out.sort_values(key, ascending=False, na_position="last")
    out["floor"] = floor if floor is not None else ""
    return out


def summarise_cells(per_fold: pd.DataFrame) -> pd.DataFrame:
    """`summarise`, once per cell, with a `cell` column.

    Each cell asks a different question and has its own floor, so folds from different
    cells are never pooled into one mean or one margin.
    """
    ok = per_fold[per_fold.status == "ok"]
    parts = []
    for cell, g in ok.groupby("cell", sort=False):
        print(f"\n--- {cell} ---")
        parts.append(summarise(g).assign(cell=cell))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def run_grid(ds: Dataset, model_names=None, **kw) -> pd.DataFrame:
    """All four cells. Cells undefined for the dataset are recorded as N/A rows, so a
    perceptual model's blank receptor-cold entry is visible rather than missing."""
    out = []
    for cell in ("random", "molecule_cold", "target_cold", "both_cold"):
        print(f"\n=== {ds.name} / {cell} ===")
        if cell in ("target_cold", "both_cold") and not ds.supports_target_cold:
            print(f"  N/A: targets are {ds.target_kind}s with no representation")
            out.append(pd.DataFrame([dict(dataset=ds.name, cell=cell, model="(all)",
                                          status="N/A: target has no representation")]))
            continue
        r = run(ds, cell, model_names, **kw)
        if not r.empty:
            out.append(r)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description="Score the benchmark arms on one dataset.")
    ap.add_argument("--dataset", default="m2or")
    ap.add_argument("--cell", default="grid",
                    choices=["grid", "random", "molecule_cold", "target_cold", "both_cold"])
    ap.add_argument("--models", default="", help="comma-separated arm names; default: floors and classical arms")
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--cutoff", type=float, default=0.60)
    ap.add_argument("--ci", action="store_true")
    ap.add_argument("--no-audit", action="store_true",
                    help="skip the leak-guarantee check (on by default; nearly free)")
    ap.add_argument("--frozen", nargs="?", const="default", default=None, metavar="DIR",
                    help="use frozen splits: the shipped ones for this dataset, or DIR")
    ap.add_argument("--out", default="oodor_results", help="output directory")
    a = ap.parse_args()

    ds = load(a.dataset)
    print(json.dumps(ds.summary(), indent=2))
    names = [m.strip() for m in a.models.split(",") if m.strip()] or None
    kw = dict(with_ci=a.ci, audit=not a.no_audit, cutoff=a.cutoff)
    if a.frozen:
        kw["frozen"] = (freeze.frozen_dir(a.dataset) if a.frozen == "default"
                        else Path(a.frozen))
    if a.max_folds:
        kw["max_folds"] = a.max_folds
    res = run_grid(ds, names, **kw) if a.cell == "grid" else run(ds, a.cell, names, **kw)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.dataset}_{a.cell}_{int(time.time())}"
    res.to_csv(out / f"{tag}_perfold.csv", index=False)
    if "status" in res.columns:
        s = summarise_cells(res)
        s.to_csv(out / f"{tag}_summary.csv", index=False)
        pd.set_option("display.width", 200)
        print("\n" + "=" * 90)
        print(s.round(4).to_string(index=False))
    print(f"\nwrote {out / (tag + '_perfold.csv')}")


if __name__ == "__main__":
    main()
