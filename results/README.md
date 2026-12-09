# Published results

Every number in the top-level README comes from a file here. This page says which file,
which column, and how to get the number back out.

A file is named `<dataset>_<cell>_<epoch seconds>_{perfold,summary}.csv`. The timestamp is
when the run started and is not a version. `perfold` has one row per (fold, arm);
`summary` has one row per arm, with the fold-paired margin and its bootstrap interval.
Bootstrap intervals depend on the random seed, so a recomputation agrees with the printed
interval to about the third decimal, not exactly.

## Reproducing a number

Floors are deterministic and reproduce to every digit: rerunning `molecule_marginal` on the
first three frozen `target_cold` folds with current library versions (scikit-learn 1.9,
SciPy and RDKit 2026 releases) gave the published pooled AUCs exactly (0.7750, 0.9111,
0.7258). Fitted arms depend on library versions: `ecfp_hgb` differed by at most 0.002 on
those folds, and the random-tag control `ecfp_randomtag_hgb` by up to 0.064, since its
score on pure noise is sensitive to the random draw. Compare fitted arms by margin over
folds, not by a single fold's AUC.

## Claim to file

| Claim | File | How to get it |
|---|---|---|
| Receptor table: `ecfp_hgb` +0.002, `ecfp_rf` +0.001, `ecfp_lr` −0.015, `ecfp_svm` −0.016, MolOR −0.061, `physchem_lr` −0.104 | `molor_folds_ALL56_perfold.csv` | 9 arms × 56 folds. Pivot `pooled_auc` on `fold_id` × `model`, subtract the `molecule_marginal` column per fold, take the mean. MolOR is `molor_seed0`. |
| MolOR 0.716, floor 0.776 | same | mean `pooled_auc` over the 56 folds: `molor_seed0` 0.7155, `molecule_marginal` 0.7761 |
| Tier confound: mean oracle 0.619, 30 of 129 folds above 0.70 | `m2or_target_cold_1795509055_summary.csv` | `tier_oracle_mean`, `n_folds_tier_confounded`, `tier_confound_cutoff` |
| Oracle "exceeds 0.85 on some folds" | `m2or_target_cold_1795509055_perfold.csv` | `tier_oracle_auc`: maximum 0.9207 (`target_cold_c86`), 4 folds above 0.85 |
| Unseen odorants: descriptor arms 0.50–0.54, per-receptor hit rate 0.846 | `m2or_molecule_cold_1794005636_summary.csv` | `pooled_auc`: the `ecfp_*` and `physchem_lr` arms span 0.5021–0.5410; `target_marginal` 0.8455 |
| Percept floor 0.587 (OpenPOM file) and 0.579 (`gslf` build) | `gslf_openpom_random_1795083699_summary.csv`, `gslf_random_1795080540_summary.csv` | `within_target_auc` of `molecule_marginal`: 0.5866 and 0.5789 |
| Pooled percept floor 0.777 | `gslf_openpom_random_1795083699_summary.csv` | `pooled_auc` of `target_marginal`: 0.7771 (the per-descriptor base rate) |

## Macro AUROC is `within_target_auc`

The percept literature reports macro AUROC: per-descriptor AUROC averaged unweighted over
descriptors. That is `within_target_auc`, which groups the test set by `target_id` (the
descriptor, on a percept dataset) and averages the per-group AUCs. `n_targets_scored` is
138 on every `gslf_openpom` fold, so no descriptor is dropped. There is no column called
`macro_auroc`.

`pooled_auc` answers a different question, and the two have different floors. On
`gslf_openpom` the pooled floor is `target_marginal` (0.777, the per-descriptor base rate)
and the macro floor is `molecule_marginal` (0.587). Quote each against its own floor.

The arm comparable to OpenPOM's published 0.871 is `ecfp_randomtag_hgb` in
`gslf_openpom_random_1795520824_summary.csv`, at 0.7513 macro AUROC.

## One cell, three files

`gslf_openpom` `random` has three published runs, none superseding another, each adding one
arm beside the same floors:

| File | Arm it adds |
|---|---|
| `gslf_openpom_random_1795083699_*` | `physchem_lr` |
| `gslf_openpom_random_1795085781_*` | `ecfp_hgb` |
| `gslf_openpom_random_1795520824_*` | `ecfp_randomtag_hgb` |

The floors agree across all three to six decimals, which is the check that the splits are
identical. No single file shows the whole cell.

## Arms in these files that this release does not include

- **`molor_seed0`** in `molor_folds_ALL56_perfold.csv` is MolOR scored from its saved
  per-fold predictions. The predictions and the 56-cluster fold definition are not part of
  this repository; the file records the scores.
- **`ecfp_grantham_hgb`, `ecfp_granthamtag_hgb`, `ecfp_shuffled_grantham_hgb`** in
  `m2or_target_cold_1795509055_*` use a per-residue pocket-chemistry encoding (58 binding
  positions × volume, composition, polarity) built from tables not distributed here. On
  129 folds their margins are −0.0094, −0.0121 and −0.0129, against −0.0142 for
  `ecfp_randomtag_hgb`: the real table is not distinguishable from the same table with its
  rows shuffled across receptors (difference +0.0035). `ecfp_grantham_hgb` and
  `ecfp_granthamtag_hgb` lose significance on the 99 unconfounded folds.

## Numbers that come from the data, not from a run

- **The label-quality tier table** (`ec50` 22.1%, `primaryScreening` 4.4%,
  `secondaryScreening` 3.5%) is a property of M2OR: `ds.pairs.groupby("tier").y.mean()` on
  `oodor.load("m2or")`, over 5,215 / 33,190 / 8,158 pairs.
- **The `gslf` cutoff sweep** is produced by `oodor cutoff-sweep --dataset gslf`.
