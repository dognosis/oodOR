# What is in this directory

Every number in the top-level README comes from a file here. This page says which
file, which column, and how to get the number back out. Where a number does **not**
come from a file here, that is said too.

A file is named `<dataset>_<cell>_<epoch seconds>_{perfold,summary}.csv`. The
timestamp is when the run started and carries no other meaning; it is not a version.
`perfold` has one row per (fold, arm), `summary` one row per arm with the fold-paired
margin and its bootstrap CI already computed.

Only the files listed in `tools/published_results.txt` are published. That file also
records what is withheld and why.

## Claim to file

| Claim in the top-level README | File | How to get it |
|---|---|---|
| Receptor table: `ecfp_hgb` +0.0021, `ecfp_rf` +0.0010, `ecfp_lr` −0.0146, `ecfp_svm` −0.0157, published model −0.0606, `physchem_lr` −0.1042 | `molor_folds_ALL56_perfold.csv` | 9 arms × 56 folds. Pivot `pooled_auc` on `fold_id` × `model`, subtract the `molecule_marginal` column per fold, take the mean. The published model is `molor_seed0`. |
| "the published model 0.716, the floor 0.776" | same | mean `pooled_auc` over the 56 folds: `molor_seed0` 0.7155, `molecule_marginal` 0.7761 |
| Grantham vs shuffled Grantham +0.0036; vs random tag +0.0048, over 129 folds | `m2or_target_cold_1795509055_summary.csv` | differences of the `margin` column: `ecfp_grantham_hgb` −0.0094 minus `ecfp_shuffled_grantham_hgb` −0.0129, and minus `ecfp_randomtag_hgb` −0.0142 |
| Tier confound: mean oracle 0.619, 30 folds above 0.70 | `m2or_target_cold_1795509055_summary.csv` | `tier_oracle_mean`, `n_folds_tier_confounded`, `tier_confound_cutoff` |
| "On some folds it exceeds 0.85" | `m2or_target_cold_1795509055_perfold.csv` | `tier_oracle_auc`: max 0.9207 on `target_cold_c86`, 4 folds above 0.85 |
| `ecfp_grantham_hgb` and `ecfp_granthamtag_hgb` lose significance on the clean 99 | `m2or_target_cold_1795509055_summary.csv` | `significant` True, `significant_clean` False, on those two rows only |
| Unseen odorants: descriptors 0.50–0.54, per-receptor hit rate 0.846 | `m2or_molecule_cold_1794005636_summary.csv` | `pooled_auc`: the five `ecfp_*`/`physchem_lr` arms span 0.5021–0.5410; `target_marginal` 0.8455 |
| Percept floor 0.587 (their file) and 0.579 (our build) | `gslf_openpom_random_1795083699_summary.csv`, `gslf_random_1795080540_summary.csv` | **`within_target_auc`**, not `pooled_auc`. `molecule_marginal` scores 0.586622 and 0.578855. |

## Macro AUROC is `within_target_auc`

The percept literature reports macro AUROC: per-descriptor AUROC, averaged unweighted
over descriptors. That is what `within_target_auc` computes — it groups the test set
by `target_id` and means the per-group AUCs, and on a percept dataset `target_id` is
the descriptor. `n_targets_scored` is 138 on every `gslf_openpom` fold, so no
descriptor is dropped from the average.

There is no column called `macro_auroc`. Do not read `pooled_auc` instead: it answers
a different question and is the larger number (0.777 against 0.587 for the same floor
on the same fold).

The arm comparable to OpenPOM's published 0.871 is `ecfp_randomtag_hgb` in
`gslf_openpom_random_1795520824_summary.csv`, at **0.7513** macro AUROC.

## One cell, three files

`gslf_openpom` `random` has three published runs, none superseding another, each
carrying a different arm beside the same floors:

| File | The arm it adds |
|---|---|
| `gslf_openpom_random_1795083699_*` | `physchem_lr` |
| `gslf_openpom_random_1795085781_*` | `ecfp_hgb` |
| `gslf_openpom_random_1795520824_*` | `ecfp_randomtag_hgb` |

The floors agree across all three to six decimals, which is the check that they are
the same splits. No single file shows the whole cell.

## Numbers that are NOT in a file here

Two tables in the top-level README are computed from the dataset or the clustering
rather than from a scored run, and nothing in this directory stores them.

- **The label-quality tier table** (`ec50` 22.1%, `primaryScreening` 4.4%,
  `secondaryScreening` 3.5%). This is a property of M2OR, not of a run. It comes back
  from `ds.pairs.groupby("tier").y.mean()` on `olfbench.load("m2or")`, over 5,215 /
  33,190 / 8,158 pairs respectively.
- **The `gslf` cutoff sweep** (0.60 → 2,282 clusters, largest 1,828; 0.70 → 3,514,
  largest 300). Produced by clustering at each cutoff via `splits.entity_clusters`,
  never written to a file. Re-deriving it means re-running the clustering.

Both reproduce, but neither is checkable from this directory alone.
