"""Score the benchmark arms on the UNMERGED v1 receptor-cold clusters -- the fold set
molOR was actually trained on -- and enter molOR itself as an arm using the
predictions it already wrote to disk.

WHOSE CLUSTERS THESE ARE. Not molOR's. `cluster_receptor_cold_clusters.csv` is
written by molOR/runs/cluster_receptor_cold.py, which is OURS: it exists to replace
molOR's name-based molor_split (molOR/utils.py:123), the rule that leaves 608 of
1,237 receptors carrying 24,791 of 46,563 pairs permanently in training. The file
sits under molOR/runs/ only because that is where our additions to the vendored tree
live. Calling it "molOR's cluster file" -- as an earlier version of this docstring
did -- invites exactly the wrong conclusion about where the fold set came from.

WHY A SEPARATE ENTRY POINT. The v1 clustering and olfbench/splits.py share an
identity definition (1 - edit/max_len), a linkage (single) and a cutoff (0.60). They
differ in one step: v1 DROPS clusters below its scoreability bar (actives >= 10 and
pairs >= 150), olfbench MERGES them into mixed folds instead (min_per_class). So the
two produce different fold sets with independent numbering, and molOR's saved
test_predictions.csv were produced on the v1 folds. To ask "is molOR's below-chance
result on c82 a property of the model or of the fold?" every arm has to be scored on
exactly those held-out pairs -- on any other fold set the comparison is not paired.

WHAT audit() MEANS HERE. Both fold sets come from our own code, so the audit is a
cross-check between two independent implementations of one rule, not an inspection
of somebody else's split. A violation would mean one of the two is wrong.

THE QUESTION THIS ANSWERS. molOR's test AUC on c82 is 0.233-0.378 across four seeds,
below chance, while on c131 it is 0.756-0.843. If the receptor-blind floors
(molecule_marginal, ecfp_hgb, ecfp_randomtag_hgb) also invert on c82, c82 is a
hostile fold and molOR is not specifically at fault. If only molOR inverts, that is
a model finding. Nothing in molOR's own output can distinguish these.

ONE ASYMMETRY, STATED. molOR carved a validation split out of its training pairs;
the arms here train on every non-held pair. So the arms see slightly more training
data than molOR did. That favours the arms, which makes "molOR beats the floor" the
conservative direction and "the floor beats molOR" the one to read carefully.

Usage:
    python -m olfbench.molor_folds --clusters 82,131 --out olfbench/results
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics, models as M, splits
from .core import MODELS, Dataset, Fold
from .datasets import MOLOR_RUNS, load
from .run import _context, _git_commit, summarise

# MOLOR_RUNS now comes from datasets.py. It was derived as
# MOLOR_DATA.parent.parent/'runs', which broke when the datasets moved to the
# repo root: it would have resolved to /mnt/e and silently lost all 56 clusters.
CLUSTER_FILE = MOLOR_RUNS / "cluster_receptor_cold_clusters.csv"


def molor_cluster_folds(ds: Dataset, cluster_ids) -> list[Fold]:
    """One fold per molOR cluster: hold out every pair whose receptor is in it."""
    cl = pd.read_csv(CLUSTER_FILE)
    assign = dict(zip(cl.seq_id.astype(str), cl.cluster))
    tgt = ds.pairs.target_id.astype(str).map(assign)
    folds = []
    for c in cluster_ids:
        held = (tgt == c).to_numpy()
        if held.sum() == 0:
            print(f"  cluster {c}: no pairs, skipped")
            continue
        y = ds.pairs.y.to_numpy()
        if len(np.unique(y[held])) < 2:
            print(f"  cluster {c}: held pairs are one class, not scoreable")
            continue
        folds.append(Fold(train=np.flatnonzero(~held), test=np.flatnonzero(held),
                          cell="target_cold", fold_id=f"molor_c{c}",
                          meta=dict(molor_cluster=int(c), source="molOR cluster file")))
    return folds


def molor_predictions(cluster: int, seed: int, test: pd.DataFrame) -> np.ndarray | None:
    """molOR's saved test scores, realigned to our test row order. None if absent."""
    f = MOLOR_RUNS / f"CLUST_rc_c{cluster}_seed{seed}" / "test_predictions.csv"
    if not f.exists() and seed == 0:
        # The 14 single-seed cluster runs are named without a _seed suffix; the 8 seed
        # replicates (c82, c131) carry one. Fall back so both layouts are scoreable.
        f = MOLOR_RUNS / f"CLUST_rc_c{cluster}" / "test_predictions.csv"
    if not f.exists():
        return None
    p = pd.read_csv(f)
    p["mol_id"] = p.id.str.split("-").str[0].astype(str)
    p["seq_id"] = p.seq_id.astype(str)
    key = p.set_index(["mol_id", "seq_id"]).prob
    idx = pd.MultiIndex.from_arrays([test.mol_id.astype(str), test.target_id.astype(str)])
    s = key.reindex(idx)
    if s.isna().any():
        print(f"    molor_seed{seed}: {int(s.isna().sum())}/{len(s)} test pairs have no "
              f"saved prediction -- arm skipped rather than imputed")
        return None
    return s.to_numpy(dtype=float)


def run_molor_folds(ds: Dataset, cluster_ids, model_names=None, seeds=(0, 1, 2, 3),
                    audit=True, out_path=None, with_ci=True) -> pd.DataFrame:
    """Score every arm on molOR's own cluster folds.

    CHECKPOINTS PER FOLD. An earlier version accumulated every row in memory and
    wrote the CSV once at the end. It was killed at fold 6 of 14 by a memory reaper
    and six completed folds -- hours of fitting -- existed only in a log file. Each
    fold is now appended to `out_path` as soon as it finishes, and a re-run reads
    that file and skips the folds already in it. Interrupting is cheap: you lose the
    fold in flight, not the run.

    The output name is deterministic (no timestamp) precisely so a re-run resumes
    into the same file instead of starting a second partial one beside it.
    """
    model_names = model_names or (M.FLOORS + M.CLASSICAL)
    folds = molor_cluster_folds(ds, cluster_ids)
    if not folds:
        return pd.DataFrame()

    done, prior = set(), []
    if out_path is not None and Path(out_path).exists():
        old = pd.read_csv(out_path)
        # Rows are appended only after a fold finishes, so a fold present in the file
        # is complete -- a partial fold is never written and will simply be redone.
        done = set(old.fold_id.unique())
        prior = [old]
        print(f"  resuming: {len(done)} fold(s) already in {out_path}, skipping them")
    folds = [f for f in folds if f.fold_id not in done]
    if not folds:
        print("  nothing left to do")
        return pd.concat(prior, ignore_index=True) if prior else pd.DataFrame()

    ctx = _context(ds, "target_cold", {})
    commit, stamp = _git_commit(), time.strftime("%Y-%m-%dT%H:%M:%S")
    rows = []
    for fold in folds:
        fold_rows = []
        train = ds.pairs.iloc[fold.train]
        test = ds.pairs.iloc[fold.test].reset_index(drop=True)
        desc = fold.describe(ds)
        if audit:
            desc.update(splits.audit(ds, fold, "target", splits.SEQ_CUTOFF))
        print(f"\n=== {fold.fold_id}: train {len(train)} test {len(test)} "
              f"({desc['n_test_actives']} active, "
              f"{desc['n_test_targets']} receptors) ===", flush=True)
        tier = metrics.by_tier(test, np.zeros(len(test)))
        print(f"    tier mix: {tier['tier_detail']}")
        print(f"    tier_oracle_auc (assay identity alone) = {tier['tier_oracle_auc']:.3f}",
              flush=True)

        def emit(name, kind, s, secs):
            r = metrics.score(test, s, with_ci=with_ci)
            r.update(status="ok", model=name, model_kind=kind, fit_seconds=round(secs, 2),
                     dataset=ds.name, dataset_fingerprint=ds.fingerprint(),
                     label_policy=ds.label_policy, target_kind=ds.target_kind,
                     git_commit=commit, run_at=stamp, **desc)
            rows.append(r)
            fold_rows.append(r)
            ci = (f" [{r['ci_lo']:.3f},{r['ci_hi']:.3f}]"
                  if "ci_lo" in r and r["ci_lo"] == r["ci_lo"] else "")
            tm, tx = r.get("tier_min_auc"), r.get("tier_max_auc")
            tier_s = ("" if tm is None or tm != tm
                      else f"  tier[{tm:.3f}-{tx:.3f}]")
            print(f"    {name:<24} pooled {r['pooled_auc']:.3f}{ci}"
                  f"  within {r['within_target_auc']:.3f}{tier_s}", flush=True)

        for seed in seeds:
            s = molor_predictions(fold.meta["molor_cluster"], seed, test)
            if s is not None:
                emit(f"molor_seed{seed}", "deep", s, 0.0)

        for name in model_names:
            cls = MODELS.get(name)
            if cls is None:
                print(f"    SKIP {name}: not registered")
                continue
            t0 = time.time()
            try:
                m = cls().fit(ds, train, ctx)
                s = np.asarray(m.predict(ds, test, ctx), dtype=float)
                emit(name, cls.kind, s, time.time() - t0)
            except Exception as e:
                r = dict(status=f"FAILED: {type(e).__name__}: {e}", model=name,
                         model_kind=cls.kind, **desc)
                rows.append(r)
                fold_rows.append(r)
                print(f"    {name}: FAILED: {type(e).__name__}: {e}", flush=True)

        if out_path is not None and fold_rows:
            f = Path(out_path)
            df = pd.DataFrame(fold_rows)
            df.to_csv(f, mode="a" if f.exists() else "w",
                      header=not f.exists(), index=False)
            print(f"    [checkpoint] {fold.fold_id} appended to {f.name} "
                  f"({len(fold_rows)} rows)", flush=True)
    return pd.concat(prior + [pd.DataFrame(rows)], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters", default="82,131")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--models", default="")
    ap.add_argument("--no-audit", action="store_true")
    ap.add_argument("--no-ci", action="store_true",
                    help="skip the bootstrap CI: 2000 draws x every arm x every fold "
                         "is most of the runtime and most of the peak memory")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    a = ap.parse_args()

    ds = load("m2or")
    ids = [int(c) for c in a.clusters.split(",") if c.strip()]
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    names = [m.strip() for m in a.models.split(",") if m.strip()] or None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"molor_folds_{a.clusters.replace(',', '-')}"
    out_path = out / f"{tag}_perfold.csv"
    res = run_molor_folds(ds, ids, names, seeds=seeds, audit=not a.no_audit,
                          out_path=out_path, with_ci=not a.no_ci)
    if res.empty:
        print("no rows")
        return
    pd.set_option("display.width", 220)
    print("\n" + "=" * 100)
    ok = res[res.status == "ok"]
    for fid, g in ok.groupby("fold_id"):
        print(f"\n--- {fid} ---")
        cols = [c for c in ("model", "pooled_auc", "ci_lo", "ci_hi", "within_target_auc",
                            "tier_min_auc", "tier_max_auc", "tier_spread", "auprc")
                if c in g.columns]
        print(g[cols].sort_values("pooled_auc", ascending=False)
              .round(4).to_string(index=False))
    print(f"\nwrote {out_path}  ({res.fold_id.nunique()} folds)")


if __name__ == "__main__":
    main()
