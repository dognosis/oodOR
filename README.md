# OODOR

**An out-of-distribution benchmark for odorant–olfactory receptor prediction.**

Receptor–odorant models are usually scored on a random split of one dataset, so the
numbers cannot be compared across papers, and almost none has a **floor**: a
chemistry-free baseline that says what the score would have been without the model.
OODOR fixes the protocol rather than the model:

- a four-cell split grid that holds out an odorant, a receptor, or both, by whole
  similarity cluster, with a recomputed audit that no training entity is too similar to a
  held-out one;
- chemistry-free floors, and identity-tag controls, scored on the same folds as every arm;
- fold-paired margins with bootstrap intervals, and a check for assay-tier confounding;
- splits frozen to a dataset fingerprint and per-fold checksums, so two papers can report
  comparable numbers.

## Install and run

```bash
pip install -e .                      # Python >= 3.11; needs rdkit and edlib
export OODOR_DATA=/path/to/data       # see docs/DATA.md for the files to download

oodor run --dataset m2or --cell grid --frozen                 # all four cells, shipped splits
oodor run --dataset m2or --cell target_cold --ci              # one cell, with intervals
oodor run --dataset gslf --cell molecule_cold --max-folds 10  # a perceptual dataset
```

```python
import oodor
ds  = oodor.load("m2or")
res = oodor.run(ds, "target_cold", oodor.models.FLOORS + oodor.models.CLASSICAL)
```

Results are written to `./oodor_results/` (change with `--out`). `oodor --help` lists the
other commands: `freeze`, `cutoff-sweep`, `neighbours`. Tests: `pip install -e .[test] && pytest`.

## The four cells

Entities are clustered by similarity (Tanimoto over ECFP4 for molecules, amino-acid
identity for receptors) and whole clusters are held out: single linkage, 0.60 cutoff.

| Cell | Held out at test | Tests |
|---|---|---|
| `random` | nothing | memorisation of the training matrix |
| `molecule_cold` | the odorant | the chemistry side |
| `target_cold` | the receptor | the protein side |
| `both_cold` | both | transfer to unseen odorants and receptors |

Single linkage guarantees that no training entity reaches the cutoff against any test
entity; average linkage does not. `splits.audit()` recomputes the maximum cross-split
similarity from each fold, independently of the clustering that produced it. A cell that
is undefined for a dataset raises: a perceptual dataset's targets are words, so
`target_cold` has no meaning there. The grid itself is from drug–target work (Park &
Marcotte 2012; Pahikkala et al. 2015); the additions here are the floors, the tier
decomposition and the freezing.

## Floors and margins

Every arm is reported against the strongest chemistry-free baseline available **in that
cell**.

- A marginal is degenerate in the cell that holds out its own axis (`target_marginal` is
  exactly 0.500 in `target_cold`), so `run.pick_floor()` chooses per cell.
- `physchem_lr` is a cheap model, not a floor, and is never the denominator.
- Margins are fold-paired: `arm − floor` is computed inside each fold and then averaged,
  with a bootstrap interval over folds. That differs from a difference of two averages
  when folds vary in size and active rate.
- Identity-tag controls (`ecfp_randomtag_hgb`, `moltag_hgb`, `moltag_randomtag_hgb`) give
  a model the identity of a receptor or molecule with no chemistry in it. An arm's margin
  over its tag control is what its encoding buys once identity is available.

## Results so far

Everything below is read from the files in [`results/`](results/); `results/README.md`
maps each number to its file and column.

### Receptor targets: no arm clears a base rate

M2OR, 56 receptor-sequence clusters. Margin of mean pooled ROC AUC against the strongest
chemistry-free floor on this cell (the per-molecule hit rate), fold-paired.

| Arm | margin vs floor | 95% CI over folds | |
|---|---|---|---|
| `ecfp_hgb` | +0.002 | [−0.006, +0.011] | ties |
| `ecfp_rf` | +0.001 | [−0.007, +0.009] | ties |
| `ecfp_lr` | −0.015 | [−0.027, −0.003] | below |
| `ecfp_svm` | −0.016 | [−0.025, −0.006] | below |
| MolOR | −0.061 | [−0.085, −0.035] | below |
| `physchem_lr` | −0.104 | [−0.126, −0.083] | below |

Mean pooled AUC: MolOR 0.716, floor 0.776. MolOR is Chithrananda, Amores & Yang, *Cell
Systems* 2026;17(9):101711. It carved a validation split out of its training pairs while
the arms here train on every non-held pair, so the arms saw slightly more data. That
favours the arms, which makes "the floor beats the model" the finding to read carefully;
read the margin as an upper bound on the model's deficit. These 56 clusters follow a
fold rule chosen for the cost of retraining a deep model per fold. The per-fold scores are
in `results/molor_folds_ALL56_perfold.csv`, but MolOR's saved predictions and the cluster
file are not part of this repository, so this table can be audited but not re-run here.

On unseen odorants (`molecule_cold`) every ECFP or descriptor arm falls to 0.50–0.54
pooled AUC, while a per-receptor hit rate scores 0.846. A pocket-chemistry receptor
encoding did no better than the same table with its rows shuffled across receptors, over
129 `target_cold` folds; those arms are not part of this release (see `results/README.md`).

### Percept targets: models clear the floor

GS-LF as OpenPOM ships it, `random` cell, macro AUROC (`within_target_auc`: per-descriptor
AUC averaged over all 138 descriptors).

| | Macro AUROC |
|---|---|
| chemistry-free floor (per-molecule hit rate) | **0.587** |
| LR + MACCS, best linear baseline, as reported by GraphNOSE | 0.848 |
| OpenPOM, as reported | 0.871 |
| GraphNOSE, as reported | 0.890 |

The perceptual literature measures real chemistry: its models sit 0.26–0.30 above a floor
that had not been measured. The benchmark discriminates; it does not only demolish.

OpenPOM's curated file encodes every unannotated (molecule, descriptor) cell as 0. The
`gslf` build here drops its 56,814 unannotated cells instead, since GoodScents and Leffingwell use
different vocabularies and a blank means "not annotated by this source", and inventing
negatives inflates AUROC. The floor sits in the same place on both: 0.587 against 0.579.
`pooled_auc` answers a different question: there the floor is the per-descriptor base
rate, 0.777.

### Assay tiers

M2OR pools three assay types whose active rates differ by a factor of six: `ec50` 22.1%,
`primaryScreening` 4.4%, `secondaryScreening` 3.5%. Scoring each pair with its own tier's
active rate, knowing nothing about chemistry, is a real AUC (`tier_oracle_auc`) and
exceeds 0.85 on some folds, so a pooled AUC on a tier-mixed test set partly measures which
assay a pair came from. Every summary row carries the confound: `tier_oracle_mean`,
`n_folds_tier_confounded`, `tier_confound_cutoff`, and `pooled_auc_clean` / `margin_clean`
/ `significant_clean` over the unconfounded folds only. On `target_cold` that is 99 of
129 folds at a cutoff of 0.70, with a mean oracle of 0.619.

## Frozen splits

`oodor/splits_frozen/m2or_v1/` holds every fold of the grid: 5 `random`, 142
`molecule_cold`, 129 `target_cold`, 10 `both_cold`. A cold fold is stored as the list of
`mol_id` or `target_id` it holds out; the `random` cell stores test row indices. Each fold
carries SHA-256 checksums, and `manifest.json` carries the dataset fingerprint. No SMILES,
sequences or measurements are stored. Rebuilding against a different version of M2OR fails
the fingerprint check rather than scoring a different dataset.

The `v2-` prefix names the hashing scheme: v2 covers SMILES and sequences as well as ids
and labels, so correcting a structure moves the fingerprint.

## Datasets

| Dataset | Target is | Cells defined | Status |
|---|---|---|---|
| `m2or` | an OR sequence | all four | **ready**: 596 molecules, 1,237 receptors, 46,563 pairs |
| `gslf` | a word ("fruity") | `random`, `molecule_cold` | **ready**: 5,862 molecules, 152 descriptors with ≥30 positives, 834,210 pairs; unannotated cells dropped |
| `gslf_openpom` | a word | `random`, `molecule_cold` | **ready**: 4,983 × 138, blanks encoded as negatives; the build every published GS-LF number uses |
| Mainland 2015, Hallem 2006, Carey 2010, M2iOR | sequence or neuron recording | all four | adapter not written; each is specified in `oodor/datasets.py` |

Single linkage at 0.60 chains on `gslf` (the largest cluster is 1,828 molecules, 31% of
the set, against 6.4% on M2OR), so no cold `gslf` result is reported yet. Cutoffs, from
`oodor cutoff-sweep --dataset gslf`: at 0.70 the largest cluster is 239 molecules, 4.1%.
See [docs/DATASETS_AND_PRIOR_ART.md](docs/DATASETS_AND_PRIOR_ART.md).

## Layout

| Path | What |
|---|---|
| `oodor/core.py` | `Dataset`, `Fold`, `Model` and the registries |
| `oodor/datasets.py` | dataset adapters |
| `oodor/labels.py` | how a spike rate or an EC50 becomes the 0/1 that is scored |
| `oodor/splits.py` | the four-cell grid and the leak audit |
| `oodor/features.py`, `models.py` | ECFP and descriptors; floors, controls and classical arms |
| `oodor/metrics.py` | pooled and within-target AUC, AUPRC, bootstrap, fold-paired margins |
| `oodor/run.py` | the fold loop, floor selection, summaries |
| `oodor/freeze.py` | writes and verifies `splits_frozen/` |
| `oodor/splits_frozen/` | the shipped splits |
| `results/` | published result tables and `README.md` mapping numbers to files |
| `docs/` | [design](docs/BENCHMARK_DESIGN.md), [data](docs/DATA.md), [prior art](docs/DATASETS_AND_PRIOR_ART.md) |

## Adding a model

A model implements `fit(ds, train, ctx)` and `predict(ds, test, ctx)` and registers
itself:

```python
from oodor.core import Model, model

@model("my_arm")
class MyArm(Model):
    def fit(self, ds, train, ctx): ...      # train: this fold's training pairs only
    def predict(self, ds, test, ctx): ...   # one score per test pair, higher = more active
```

Three rules the code enforces: a model never sees test pairs; a cold split states its
guarantee and `audit()` verifies it from the fold; an undefined cell raises instead of
returning a meaningless number. An arm that needs a receptor sequence declares
`target_feature_source = "sequence"` and is skipped, with a message, on perceptual data.

## Limitations

- The percept numbers are the `random` cell only, which is in-distribution. No cold
  percept number is quoted, for the chaining reason above.
- Sample sizes differ by cell: `target_cold` has 129 folds, `both_cold` has 10. A
  `both_cold` margin carries less weight than a `target_cold` one.
- The benchmark has floors and no ceiling: no replicate or inter-annotator agreement that
  says what a perfect model could score.
- One receptor dataset is a narrow base. Four more adapters are specified, none written.
- There is no ESM or other sequence-derived arm in this release.
- `results/` is the source of truth. Read the CSVs, not a remembered headline.

## Licence

| What | Licence |
|---|---|
| Code | MIT, see [LICENSE](LICENSE) |
| `oodor/splits_frozen/`, `results/` | CC BY 4.0, see [LICENSE-DATA](LICENSE-DATA) |
| M2OR, GoodScents, Leffingwell, the OpenPOM GS-LF file | not covered; use them under their own terms ([docs/DATA.md](docs/DATA.md)) |

## Citing

There is no preprint yet. Please cite the repository and the git tag you ran against
(`v0.1.0` is the first release) together with the `dataset_fingerprint` in
`oodor/splits_frozen/m2or_v1/manifest.json`.
