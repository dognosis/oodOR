# Source data

OODOR ships split specifications and result tables, not datasets. To run it you download
the source files once and put them in one folder.

```bash
export OODOR_DATA=/path/to/folder     # default: ./data
```

| Dataset | File to place in `$OODOR_DATA` | Where it comes from |
|---|---|---|
| `m2or` | `M2OR_original_mol_OR_pairs.csv` | [`microsoft/olfaction`](https://github.com/microsoft/olfaction), `data/datasets/M2OR_original_mol_OR_pairs.csv` |
| `m2or` | `seqs_with_annotations.csv` | same repository, `data/datasets/M2OR/seqs_with_annotations.csv` (save it without the `M2OR/` folder) |
| `gslf` | `goodscents_leffingwell_all_percepts.csv` | same repository, `data/datasets/goodscents_leffingwell_all_percepts.csv` |
| `gslf_openpom` | `curated_GS_LF_merged_4983.csv` | [`BioMachineLearning/openpom`](https://github.com/BioMachineLearning/openpom), `openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv` |

The M2OR files are the preprocessed copy used by MolOR (Chithrananda, Amores & Yang,
*Cell Systems* 2026), derived from the M2OR database (Lalis et al., *Nucleic Acids Res*
2024; [m2or.chemsensim.fr](https://m2or.chemsensim.fr/)). They are semicolon-separated.
The adapter reads these columns: `mol_id`, `seq_id`, `canonicalSMILES`,
`mutated_Sequence`, `_DataQuality`, `Responsive` from the pairs file, and `seq_id`,
`gene_id`, `Mutation` from the annotations file.

Other settings:

```bash
export OODOR_CACHE=/path/to/cache     # default: ~/.cache/oodor
```

The cache holds pairwise similarity matrices, built on first use and reused after that.

## Checking you have the right version

The frozen splits record the fingerprint of the dataset they were cut from. Running with
`--frozen` rebuilds every fold from its entity list and refuses to continue if the
fingerprint or any fold checksum differs:

```bash
oodor run --dataset m2or --cell target_cold --frozen --max-folds 3
```

A mismatch means your files are not the version the splits were cut from, for example
because upstream corrected a structure or a sequence. The fingerprint covers SMILES and
sequences as well as ids and labels, so such a correction is caught.

## Licences

This repository does not grant rights to the source data. As reported by the hosting
platform at the time of writing: `microsoft/olfaction` and `BioMachineLearning/openpom`
are MIT-licensed, and `chemosim-lab/M2OR` is Apache-2.0. The terms of the underlying
GoodScents and Leffingwell data are those of their original sources; check them before
redistributing anything derived from them.
