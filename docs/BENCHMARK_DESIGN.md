# OODOR design

## Summary

There is no common test set in receptor–odorant prediction. Every paper reports a number
on its own split, so the numbers cannot be compared, and none has a floor underneath it.
OODOR fixes the protocol rather than the model: one split grid, one set of floors,
several datasets, every arm retrained per fold.

## One form for every dataset

Every dataset in the field is a sparse matrix of (molecule × target) → response. Only
the meaning of a target changes.

| Dataset | target is | label | cells defined |
|---|---|---|---|
| M2OR, M2iOR | an OR sequence | binary | all four |
| Mainland 2015 | an OR sequence | luciferase dose–response | all four |
| Hallem 2006, Carey 2010 | an empty-neuron recording of one OR | spike rate | all four |
| GoodScents/Leffingwell | a word ("fruity") | binary | random, molecule-cold only |

`oodor.Dataset` holds exactly that. One split implementation then serves all of them, and
one model is scored on all of them without per-dataset glue.

## The four cells

| Cell | Held out at test | Tests |
|---|---|---|
| `random` | nothing | memorisation of the training matrix |
| `molecule_cold` | the odorant | the chemistry side |
| `target_cold` | the receptor | the protein side |
| `both_cold` | both | transfer |

**Clusters, not names.** Entities are clustered by similarity (Tanimoto over ECFP4 for
molecules, amino-acid identity for receptors) and whole clusters are held out, single
linkage, 60% cutoff. Single linkage guarantees that no training entity exceeds the cutoff
against any test entity; average linkage does not. `splits.audit()` recomputes the
guarantee from the fold itself, so no fold is trusted on the strength of the clustering
that produced it.

**Fold inclusion.** The default rule is leave-one-cluster-out, with clusters too small to
score merged until each fold holds at least 5 actives and 5 inactives (`min_per_class=5`,
`merge_small=True`). Merging is sound because single linkage makes every cross-cluster
pair fall below the cutoff, so holding out the union of two clusters leaves training
still below the cutoff against every held entity. The guarantee belongs to the cut, not to
how many clusters share a fold. Without merging, an imbalanced dataset silently discards
the small and rare clusters, which is a selection effect. On M2OR the rule gives 142
molecule-cold and 129 receptor-cold folds.

**An undefined cell says so.** A perceptual dataset's targets are words with no
representation, so `target_cold` raises instead of returning a number. A molecule-only
model enters through `random` and `molecule_cold` and is scored there against the same
floors.

## Labels

Binarising a continuous reading is a modelling decision, so it is named, versioned and
recorded in every result row (`oodor/labels.py`).

| Policy | For | Default | Note |
|---|---|---|---|
| `native_binary` | M2OR, M2iOR, GS-LF | none | pass-through |
| `delta_spikes` | Hallem, Carey | ≥ 50 spikes/s over solvent | inhibition scores 0 |
| `abs_delta_spikes` | Hallem, Carey | ≥ 50 | counts inhibition as a response |
| `ec50_cutoff` | Mainland, M2OR dose–response | ≤ 100 µM | no fit scores 0 |
| `percentile` | any continuous | top 10% within each target | control: fixes the active rate, removing the promiscuity signal |

Pooled AUC depends on the threshold through the active rate, and a model good at ranking
targets by promiscuity gains as the threshold moves. A headline number on a continuous
dataset should therefore survive `labels.sweep()`. The continuous value stays in
`pairs.value`, so Spearman ρ sits beside every AUC.

There is no single leaderboard: one per (dataset, label policy). The comparable axis
across them is the cell, not the score.

## The arms

A result is readable only if all tiers are on the same folds.

| Tier | Arms | Cost |
|---|---|---|
| Floors | `molecule_marginal`, `target_marginal`, `marginal_product`, `physchem_lr` | seconds |
| Classical | `ecfp_lr`, `ecfp_rf`, `ecfp_hgb`, `ecfp_svm` | minutes |
| Identity controls | `ecfp_randomtag_hgb`, `moltag_hgb`, `moltag_randomtag_hgb` | minutes |
| Deep | MolOR, Hladiš 2023, LORAX, Chemprop/GNN | hours per fold; not included |

`marginal_product` is the baseline of Lalis et al. 2024, P(m activates r) ≈ B̂ₘ·B̂ᵣ,
reimplemented with both broadness terms estimated on training pairs only. Their version
estimates them on a table that, as far as the paper states, includes their test pairs, so
their reported AUROC of 0.72 is in-sample. This is the out-of-sample version of the same
model.

`ecfp_randomtag_hgb` gives the model a receptor vector with the right width and the right
per-cluster resolution but no chemistry. The reportable quantity for any receptor-aware
arm is `arm − random_tag`: what the sequence buys once receptor identity is already
available. A per-receptor tag would give the control a resolution no real encoding has and
rig the comparison. `moltag_hgb` and `moltag_randomtag_hgb` are the molecule-side mirror,
so either axis can be checked for being read as chemistry rather than looked up.

## Compute

No published checkpoint can be scored: cold-receptor results only mean something if the
model never saw those receptors, and every released checkpoint was trained on everything.
So each deep model is retrained once per fold.

| Layer | Cost |
|---|---|
| Floors, classical arms and controls, all defined cells (about 40 folds × 7 arms per dataset) | about 9 CPU-hours per dataset |
| One deep model, about 40 folds at MolOR's measured 2.2 h per fold | about 88 GPU-hours per dataset |

The classical layer across several datasets is a weekend of CPU time. Deep arms are added
one at a time, cheapest first, each as a separate release.

## Conflict of interest

A benchmark's authors may later evaluate their own models on it, and this benchmark's
first reported result is that someone else's model loses on it. That is not disqualifying,
but the design has to handle it:

- fix the floors and the primary metric before the authors' own model exists;
- keep a held-out test split that is not scored against during development;
- report every model, the authors' included, under the same per-fold retraining rule.
