# olfbench: a benchmark for machine olfaction

Draft 2026-11-05 · @mohith

## Summary

There is no common test set in receptor–odorant prediction. Every paper reports a
number on its own split, so the numbers cannot be compared and none of them has a
floor underneath it. This document specifies a benchmark that fixes the protocol
rather than the model: one split grid, one set of floors, several datasets, and
every arm retrained per fold. The code skeleton is in `olfbench/`.

It exists because we want to build a model and there is nothing to evaluate it
against. That motive is also the main risk to the benchmark's credibility — see
**Conflict of interest** at the end.

## The unification

Every dataset in this field is a sparse matrix of (molecule × target) → response.
Only the target changes.

| Dataset | target is | label | cells defined |
|---|---|---|---|
| M2OR, M2iOR | an OR sequence | binary | all four |
| Mainland 2015 | an OR sequence | luciferase dose–response | all four |
| Hallem 2006, Carey 2010 | an empty-neuron recording of one OR | spike rate | all four |
| GoodScents/Leffingwell | a word ("fruity") | binary | random, molecule-cold only |

`olfbench.Dataset` holds exactly that. One split implementation then serves all of
them, and one model is scored across all of them without per-dataset glue.

## The four cells

| Cell | Held out at test | What it tests |
|---|---|---|
| `random` | nothing | memorisation of the training matrix |
| `molecule_cold` | the odorant | the chemistry side |
| `target_cold` | the receptor | the protein side |
| `both_cold` | both | genuine transfer |

**Clusters, not names.** Entities are clustered by similarity — Tanimoto over ECFP4
for molecules, amino-acid identity for receptors — and whole clusters are held out,
single linkage, 60% cutoff. Single linkage is what gives the guarantee *no training
entity exceeds the cutoff against any test entity*. Average linkage does not: it left
383 cross-cluster pairs above 60% in our own earlier runs. `splits.audit()`
recomputes the guarantee from the fold itself, so no fold is trusted on the strength
of the clustering that produced it.

**Where a cell is undefined, it says so.** A perceptual dataset's targets are words
with no representation, so `target_cold` raises instead of returning a number. A
molecule-only model — anything mapping structure to descriptor with no receptor input
— enters through `random` and `molecule_cold` and is scored there against the same
floors. That is a declared boundary, not a gap.

## Labels

Three of the datasets we want are not binary. Converting them is a modelling decision,
so it is named, versioned and recorded in every result row (`olfbench/labels.py`).

| Policy | For | Default | Note |
|---|---|---|---|
| `native_binary` | M2OR, M2iOR, GS-LF | — | pass-through |
| `delta_spikes` | Hallem, Carey | ≥ 50 spikes/s over solvent | inhibition scores 0 |
| `abs_delta_spikes` | Hallem, Carey | ≥ 50 | counts inhibition as a response |
| `ec50_cutoff` | Mainland, M2OR dose–response | ≤ 100 µM | no fit scores 0 |
| `percentile` | any continuous | top 10% within each target | control: fixes the active rate, removing the promiscuity signal from the labels |

**The trap.** Pooled AUC depends on the threshold through the active rate, and a model
good at ranking targets by promiscuity gains as the threshold moves. So a headline
number on a continuous dataset is not reportable until it survives `labels.sweep()`.
The continuous value stays in `pairs.value`, so Spearman ρ sits beside every AUC.

**There is no single leaderboard.** One leaderboard per (dataset, label policy). The
comparable axis across them is the *cell*, not the score.

## The arms

A result is readable only if all three tiers are on the same folds.

| Tier | Arms | Cost |
|---|---|---|
| Floors | `molecule_marginal`, `target_marginal`, `marginal_product` (Lalis 2024, refit out-of-sample), `physchem_lr` | seconds |
| Classical | `ecfp_lr`, `ecfp_rf`, `ecfp_hgb`, `ecfp_svm` | minutes |
| Pair + control | `ecfp_esm_hgb`, `ecfp_randomtag_hgb` | minutes |
| Deep | MolOR, Hladiş 2023, LORAX, Chemprop/GNN | **hours per fold** |

`marginal_product` matters: it is Lalis et al.'s own baseline (P(m activates r) ≈
B̂m·B̂r, quoted at AUROC 0.72), reimplemented with both broadness terms estimated on
training pairs only. Their version estimates them on a table containing their test
pairs with no exclusion stated, so 0.72 is in-sample. Ours is the out-of-sample
version of the same model, and it is the number a new model has to beat.

`ecfp_randomtag_hgb` is the control with teeth. It gives the model a receptor vector
with the right width and the right **per-cluster** resolution but no chemistry. The
reportable quantity for any receptor-aware arm is `arm − random_tag`: what the
sequence buys once receptor *identity* is already available. A per-receptor tag would
give the control a resolution no real encoding has and rig the comparison.

## Compute, honestly

The expensive constraint is that **no published checkpoint can be scored**. Cold-receptor
results only mean something if the model never saw those receptors, and every released
checkpoint was trained on everything. So each deep model is retrained once per fold.

| Layer | Per dataset | Across 6 datasets |
|---|---|---|
| Floors + classical + control, all defined cells (~40 folds × 7 arms) | ~9 CPU-hours | **~2 CPU-days** |
| One deep model, ~40 folds at MolOR's measured 2.2 h/fold | ~88 GPU-hours | ~22 GPU-days |
| Four deep models | ~15 GPU-days | **~1.5–3 GPU-months** |

One RTX 4070 SUPER, 12 GB. The classical layer across everything is a weekend. The
deep layer as specified does not fit on this machine this year.

**What that means for sequencing.** Ship the classical layer across all datasets and
all defined cells first. It is complete, cheap, and on its own it is the paper: it puts
a measured floor under Lalis's 0.88 SVM, which is the field's reference point and has
never been measured on a leak-free split. Add deep arms one at a time, cheapest first,
and treat each as a separate release.

## Status

Written and smoke-tested (`olfbench/`): core types, registries, label policies,
cluster splits + leak audit, metrics (pooled AUC, within-target AUC, AUPRC, cluster
bootstrap, fold-paired margins), 10 arms, adapters for M2OR and GoodScents/Leffingwell,
and a CLI.

Not written: adapters for Hallem, Carey, M2iOR, Mainland (all four are specified in
`datasets._PENDING` with their source and label policy); the ESM pooling step
(`olfbench/build_esm.py`); deep-model adapters; frozen split files.

## Open decisions

1. **Which deep arms, in what order.** Driven entirely by the GPU budget above.
   Whether LORAX and Hladiş have runnable released code is unverified.
2. **Redistribution.** M2OR's licence is unconfirmed and Saito 2009 is explicitly
   no-redistribution, so `olfbench` ships adapters and split *ID lists*, never data.
   That is how TDC and MoleculeACE handle it. Needs confirming with the M2OR authors
   before any public release.
3. ~~**Default fold-inclusion rule.**~~ **DECIDED 2026-11-09.** The primary rule is
   leave-one-cluster-out at 60% similarity under single linkage, with clusters too
   small to score **merged** until each fold holds at least 5 actives and 5 inactives
   (`min_per_class=5`, `merge_small=True`). Merging is legitimate because single
   linkage guarantees every cross-cluster pair is below the cutoff, so holding out
   A union B leaves training still below the cutoff against every held entity -- the
   guarantee is a property of the cut, not of how many clusters share a fold. The
   leak audit recomputes this from each fold independently of the clustering.

   This yields 142 molecule-cold and 129 receptor-cold folds, and it is what every
   number in `olfbench/results/` was computed on. Superseded: the 15-fold rule
   (training restricted to high-quality tiers) and the 24-fold rule (training on all
   tiers, test labels restricted), whose disagreement -- grantham 0.556 vs 0.577 at
   the same cutoff and tier -- is what forced the decision. Those numbers stay in
   `RECEPTOR_ACTIVATION_FINDINGS.md` as history and are not quotable as current.

   Note the scope: molOR's GPU cluster folds use a DIFFERENT rule (>=150 pairs and
   >=10 actives, unmerged, 56 clusters) because each fold costs a retrain. That is a
   separate experiment on a separate fold set and is labelled as such; it is not a
   second benchmark cell.

## Conflict of interest

We are building a benchmark on which our own model will later be evaluated, and the
benchmark's first published result is that someone else's model loses on it. That is
not disqualifying, but it has to be handled in the design or reviewers will handle it
for us:

- Pre-register the floors and the primary metric before our model exists.
- Keep a held-out test split that we do not score against during development.
- Report our model under the same per-fold retraining rule as everyone else's.
