# oodOR

**An out-of-distribution benchmark for odorant–olfactory receptor prediction.**

*Out-Of-Distribution odorant–Olfactory Receptor prediction.* The Python package is
still imported as `olfbench`; renaming it is a separate change, tracked in
[ROADMAP.md](ROADMAP.md).

Every cell of the grid holds out a kind of novelty the model will actually meet: an
odorant it has never smelled, a receptor it has never seen, or both. It fixes the
**protocol**, not the model — one OOD split grid, one set of floors, every arm
retrained per fold, and splits frozen to a checksum so two papers can report
comparable numbers.

> **Status: private, pre-release.** Two of three target kinds are scored end to end.
> Four dataset adapters are not built. See
> [Before this can go public](#before-this-can-go-public).
>
> An abstract on this work was accepted to DOS 2026 (Tokyo, 9-10 December) for oral
> presentation.

## The problem it exists to fix

There is no common test set in receptor–odorant prediction. Every paper reports a
number on its own split, so the numbers cannot be compared — and almost none of them
has a **floor** underneath it, a chemistry-free baseline that says what the number
would have been without the model.

Our own result is the argument for the benchmark. On leak-free splits of M2OR,
MolOR — Chithrananda, Amores & Yang, *Cell Systems* 2026;17(9):101711,
doi:10.1016/j.cels.2026.101711 — scores **below** the receptor-blind floor. The
ranking inverts with the split design. If that can happen to one model it can
happen to any of them, and nobody would currently notice.

## What it has found so far

The headline is a **contrast**, and it is the reason to trust either half.

### On receptor targets, nothing beats a base rate

M2OR, 56 receptor-sequence clusters -- every cluster trainable under the protocol, all
trained here. Fold-paired margins against the strongest chemistry-free floor, which on
this cell is the per-molecule hit rate.

| Arm | margin vs floor | 95% CI over folds | |
|---|---|---|---|
| `ecfp_hgb` | +0.0021 | [-0.0063, +0.0109] | ties |
| `ecfp_rf` | +0.0010 | [-0.0067, +0.0089] | ties |
| `ecfp_lr` | -0.0146 | [-0.0272, -0.0032] | **below** |
| `ecfp_svm` | -0.0157 | [-0.0254, -0.0055] | **below** |
| **MolOR** | **-0.0606** | **[-0.0854, -0.0348]** | **below** |
| `physchem_lr` | -0.1042 | [-0.1261, -0.0827] | **below** |

Mean pooled ROC AUC: MolOR 0.716, the floor 0.776. **No arm tested
clears the floor.** The two best tie it.

**One asymmetry, and it runs against this result.** MolOR carved a validation split
out of its training pairs; the arms here train on every non-held
pair. So the arms saw slightly more training data than it did. That favours the
arms, which makes "the model beats the floor" the conservative direction and "the
floor beats the model" — the row above — the one to read carefully. Closing it means
retraining the model per fold under the same rule, which `docs/BENCHMARK_DESIGN.md`
prices at roughly 88 GPU-hours. Until that is run, read the margin as an upper bound
on the model's deficit, not a point estimate of it.

The receptor encoding buys nothing either. Over 129 `target_cold` folds, real Grantham
chemistry is indistinguishable from Grantham **with its values shuffled** (+0.0036,
CI [-0.0067, +0.0141]) and from a random receptor tag (+0.0048, CI [-0.0038, +0.0137]).

And on unseen odorants, every structural descriptor falls to chance (0.50-0.54) while a
per-receptor hit rate scores 0.846 -- a gap of 0.33 in the baseline's favour.

### On percept targets, models clear the floor comfortably

Same protocol, same floors, run on OpenPOM's own curated GS-LF file so the numbers are
directly comparable to the published ones. Macro AUROC, the metric those papers use.

Macro AUROC is the `within_target_auc` column: per-target AUC averaged unweighted
over targets, which on a percept dataset means per-descriptor, over all 138. It is
not `pooled_auc`, which answers a different question and is the larger number.

| | Macro AUROC |
|---|---|
| chemistry-free floor (per-molecule hit rate) | **0.587** |
| LR + MACCS, best linear baseline (GraphNOSE Table 3) | 0.848 |
| OpenPOM | 0.871 |
| GraphNOSE | 0.890 |

**The perceptual literature is measuring real chemistry** -- 0.26 to 0.30 above a floor
nobody had measured. The benchmark discriminates; it does not simply demolish. That is
what makes the receptor result above worth taking seriously.

One caveat we report rather than bury: OpenPOM's curated file encodes every unannotated
(molecule, descriptor) cell as a **0**. Our own `gslf` build drops those 725,812 cells,
because GoodScents and Leffingwell use different descriptor vocabularies and a blank
means "this source did not annotate it". Inventing negatives inflates AUROC. We measure
the floor on their file anyway, invented negatives and all, because that is the file
their numbers live on. Both builds put the floor in the same place: 0.587 against 0.579.

## The four cells — one axis of out-of-distribution each

Entities are clustered by similarity — Tanimoto over ECFP4 for molecules, amino-acid
identity for receptors — and **whole clusters** are held out, single linkage, 60%
cutoff.

| Cell | Held out at test | What it tests |
|---|---|---|
| `random` | nothing | in-distribution; memorisation of the training matrix |
| `molecule_cold` | the odorant | the chemistry side |
| `target_cold` | the receptor | the protein side |
| `both_cold` | both | fully out-of-distribution; genuine transfer |

Single linkage is what gives the guarantee *no training entity exceeds the cutoff
against any test entity*. Average linkage does not. `splits.audit()` recomputes the
maximum cross-split similarity from the fold itself, independently of the clustering
that produced it, so the guarantee is checked rather than assumed.

An undefined cell says so. A perceptual dataset's targets are words, so `target_cold`
raises rather than returning a meaningless number.

## The floor rule

Every arm is reported against the **strongest chemistry-free baseline available in
that cell**, not against a global baseline and not against a cheap model.

- Marginals are degenerate in the cell that holds out their own axis — `target_marginal`
  is exactly 0.500 in `target_cold` by construction. `run.pick_floor()` handles that
  rather than quoting a 0.500 as if it were a result.
- `physchem_lr` is **not** floor-eligible. It is a cheap *model*, not a floor. Calling
  a weak model a baseline is the conflation this benchmark is meant to remove.
- Margins are **fold-paired**: `arm − floor` is computed inside each fold and then
  averaged, with a bootstrap CI over folds (`metrics.paired_delta`). That is not the
  same quantity as a difference of two averages, and the difference matters when folds
  vary in size and active rate.

## Label-quality tiers

M2OR pools three assay types whose active rates differ by a factor of six:

| Tier | Active rate |
|---|---|
| `ec50` | 22.1% |
| `primaryScreening` | 4.4% |
| `secondaryScreening` | 3.5% |

Scoring every pair by its own tier's active rate alone — knowing nothing about
chemistry — is a real AUC, reported as `tier_oracle_auc`. On some folds it exceeds
0.85. Any pooled AUC on a tier-mixed test set is partly measuring which assay the pair
came from. The benchmark reports the tier spread next to every pooled number so the
reader can see how much of it is that.

Every summary row also carries the confound explicitly: `tier_oracle_mean`,
`n_folds_tier_confounded`, `tier_confound_cutoff`, and `pooled_auc_clean` /
`margin_clean` / `significant_clean` recomputed over the unconfounded folds only. On
the receptor-cold cell that is 99 of 129 folds at a cutoff of 0.70, with a mean tier
oracle of 0.619. Two arms that read below the floor on all 129 folds,
`ecfp_grantham_hgb` and `ecfp_granthamtag_hgb`, lose significance on the clean 99. The
other margins move very little and none changes sign.

## Frozen splits

`olfbench/splits_frozen/m2or_v1/` holds the exact folds, as **integer indices** into
the source table with per-fold SHA checksums and a dataset fingerprint — not the
underlying rows. Re-running against a different version of M2OR fails the fingerprint
check instead of silently scoring a different dataset.

The `v2-` prefix names the hashing scheme, not the split spec. v2 hashes the SMILES
and the sequences as well as the ids and labels, so correcting a structure moves the
fingerprint; v1 hashed ids and labels only and did not. Both are 16 hex characters, so
the prefix is what keeps a v1 number and a v2 number from being compared by mistake.
The split spec is still `v1` and the folds are unchanged: all 286 of them re-froze
under v2 with identical `sha_train`, `sha_test` and `test_indices`.

```json
{"version": "v1", "dataset_fingerprint": "v2-cb35c2eb5ce8a83a",
 "n_pairs": 46563, "n_molecules": 596, "n_targets": 1237,
 "linkage": "single", "mol_cutoff": 0.6, "seq_cutoff": 0.6,
 "cells": {"random": 5, "molecule_cold": 142, "target_cold": 129, "both_cold": 10}}
```

This is also what keeps the licence story clean: we redistribute a *split
specification*, not someone else's data.

## Datasets

| Dataset | Target is | Cells defined | Status |
|---|---|---|---|
| **M2OR** | an OR sequence | all four | **live** — 596 molecules, 1,237 receptors, 46,563 pairs |
| **GoodScents + Leffingwell** (`gslf`) | a word ("fruity") | `random`, `molecule_cold` | **live** — 5,862 molecules, 152 descriptors ≥30 positives, 834,210 pairs; unannotated cells dropped, not zeroed |
| **GS-LF as OpenPOM ships it** (`gslf_openpom`) | a word | `random`, `molecule_cold` | **live** — 4,983 × 138, blanks encoded as negatives. The comparability build: every published GS-LF number is measured on this file |
| Mainland 2015 | an OR sequence | all four | specified, not built |
| Hallem 2006 | an empty-neuron recording | all four | specified, not built |
| Carey 2010 | an empty-neuron recording | all four | specified, not built |
| M2iOR | an insect OR | all four | specified, not built |

Each pending adapter has its source and label policy written down in
`datasets._PENDING`; none of them is speculative, all four are unbuilt.

## Run it

```bash
pip install -e .

# all four cells, floors + classical arms
python -m olfbench.run --dataset m2or --cell grid

# one cell, with the leak guarantee recomputed per fold and CIs
python -m olfbench.run --dataset m2or --cell target_cold --audit --ci

# a perceptual dataset: receptor cells come back N/A by design
python -m olfbench.run --dataset gslf --cell grid --max-folds 10
```

```python
import olfbench as ob
ds  = ob.load("m2or")
res = ob.run(ds, "target_cold", ob.models.FLOORS + ob.models.CLASSICAL)
```

Data location is `$OLFACTION_DATA`, which defaults to the current working
directory. `olfbench/paths.py` holds every other location, each with its own
environment override. The source datasets are not in this repo.

## Layout

| Path | What |
|---|---|
| `olfbench/core.py` | `Dataset`, `Fold`, `Model`, the three registries |
| `olfbench/datasets.py` | adapters; two live, four specified and pending |
| `olfbench/labels.py` | how a spike rate or an EC50 becomes the 0/1 that gets scored |
| `olfbench/splits.py` | cluster-based four-cell grid + the leak audit |
| `olfbench/features.py` | ECFP, physchem descriptors, pooled ESM-650M |
| `olfbench/models.py` | floors, controls, classical arms |
| `olfbench/metrics.py` | pooled AUC, within-target AUC, AUPRC, cluster bootstrap, fold-paired margins |
| `olfbench/run.py` | the fold loop, floor selection, the CLI |
| `olfbench/freeze.py` | writes and verifies `splits_frozen/` |
| `olfbench/nn_tanimoto.py` | near-duplicate structure of a molecule set |
| `olfbench/molor_folds.py` | scores MolOR's saved per-fold predictions against the floors |
| `docs/BENCHMARK_DESIGN.md` | design and rationale, including conflict of interest |
| `docs/DATASETS_AND_PRIOR_ART.md` | prior art that must be cited, and what each does differently |
| `tools/sync_from_monorepo.sh` | one-way export from the working repo into this one |
| `tools/published_results.txt` | which result files that export publishes, and why the rest are not |
| `olfbench/results/README.md` | which file and column each number in this document comes from |

## Three rules the code enforces

1. **A model never sees test pairs.** `fit(ds, train, ctx)` gets one fold's training
   pairs; that is the entire contract.
2. **A cold split states its guarantee**, and `splits.audit()` verifies it from the
   fold rather than trusting the clustering.
3. **An undefined cell raises** instead of returning a meaningless number.

## Before this can go public

These are blockers, in order. Nothing here is cosmetic.

1. ~~**No licence.**~~ Done: MIT for the code (`LICENSE`), CC BY 4.0 for the split
   files and result CSVs (`LICENSE-DATA`). The two are separate because one is
   software and the other is data. Neither covers the source datasets.
2. ~~**Source-data terms.**~~ Checked: shipping indices and checksums rather than
   rows is compatible with the source datasets' terms. No molecule structure, no
   sequence and no measurement leaves those sources through this repository, which
   is what `LICENSE-DATA` states and what `splits_frozen/` can be audited for.
3. **The fold rule does not port to `gslf` as written, and we now know the price.**
   Single linkage at 0.60 chains: the largest cluster is 1,828 molecules, 31% of all
   5,862, against 6.4% on M2OR. Raising the cutoff breaks the chain but weakens the
   guarantee, and the sweep is the honest way to present that:

   | cutoff | clusters | largest | % of set |
   |---|---|---|---|
   | 0.60 | 2,282 | 1,828 | 31.2% |
   | 0.65 | 2,985 | 711 | 12.1% |
   | **0.70** | 3,553 | **239** | **4.1%** |
   | 0.80 | 4,187 | 75 | 1.3% |

   At 0.70, `gslf`'s largest cluster is 4.1% of the set against M2OR's 6.4% at 0.60,
   so it is structurally milder than the dataset the rule was chosen on. The full
   sweep, both axes, is in `docs/DATASETS_AND_PRIOR_ART.md`; reproduce it with
   `python -m olfbench.cutoff_sweep --dataset gslf`. No cold `gslf` number is quoted
   above, because the rule is not settled. DataSAIL remains the principled answer.
4. ~~**Hardcoded absolute paths.**~~ Done: every location now lives in
   `olfbench/paths.py` behind an environment variable (`OLFACTION_DATA`,
   `OLFBENCH_ESM`, `OLFBENCH_POC60`, `OLFBENCH_CONG`, `OLFBENCH_M2OR_RECEPTORS`).
   No module names an absolute path, and the package loads from any working
   directory. The driver scripts that hardcoded a conda environment do not ship.
5. ~~**`results/` is a working directory, not a published one.**~~ Done:
   `results/README.md` maps every number in this document to its file and column,
   states that the percept literature's macro AUROC is the `within_target_auc`
   column (there is no column called `macro_auroc`, and `pooled_auc` is a different
   and larger number), and explains the one cell that has three non-superseding
   runs. `tools/published_results.txt` is an allowlist, so a superseded run cannot
   drift into the published set, and it records what is withheld and why. The
   personal driver scripts do not ship: `tools/sync_from_monorepo.sh` excludes them.

6. **Four adapters unbuilt.** One live receptor dataset of 596 molecules is the single
   biggest weakness of the whole thing. `carey` is first.
7. **No ceiling.** The benchmark has floors and no ceiling — no inter-annotator or
   replicate agreement that says what a perfect model could score. Comparable work
   (ODIEU, Cichońska, Keller, Kampakis) has the ceiling and no floor. Having both is
   the position worth holding.
8. **`build_esm.py` has not been run**, so the ESM arm raises.

## Honest limitations

- The four-cell grid is **not ours**. Park & Marcotte and Pahikkala et al. defined it
  for drug–target interaction. The contribution is the floors, the tier decomposition
  and the freezing, not the grid.
- The receptor numbers above are final; the percept numbers are the `random` cell only,
  which is in-distribution. No cold percept number is quoted, for the reason in blocker 3.
- `olfbench/results/` is the source of truth. Read the CSVs, not a remembered headline.
- Sample sizes differ sharply by cell: `target_cold` has 129 folds, `both_cold` has 10.
  A `both_cold` margin is not evidence of the same weight as a `target_cold` one.

## Licence

| What | Licence |
|---|---|
| The code | MIT — see [LICENSE](LICENSE) |
| `olfbench/splits_frozen/`, `olfbench/results/` | CC BY 4.0 — see [LICENSE-DATA](LICENSE-DATA) |
| M2OR, GoodScents, Leffingwell, the OpenPOM GS-LF file | **Not ours to license.** Get them from their own sources, under their own terms |

The split files are integer indices with checksums, not rows: no SMILES, no
sequences, no activity values. That is what makes them redistributable at all.

## Versions

`v0.1.0` is this first release. Versions are git tags, so a paper can name the exact
state it ran against — and the `dataset_fingerprint` in
`olfbench/splits_frozen/m2or_v1/manifest.json` names the exact folds. Quote both.

The four items still open under [Before this can go public](#before-this-can-go-public)
are why this is `0.1.0` and not `1.0.0`.

## Citing

Not yet. There is no preprint. Wait for the DOI.
