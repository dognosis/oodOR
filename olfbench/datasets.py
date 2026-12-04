"""Dataset adapters. Each returns the common Dataset form and nothing else.

An adapter's job is narrow on purpose: read the source, name the label policy, hand
back (molecule x target) pairs. No filtering that is really a modelling choice, and
no silent de-duplication -- anything that changes what is scored is an argument with
a default that is printed in the result rows.

LICENCE. M2OR's licence is not confirmed (docs/DATASETS_AND_PRIOR_ART.md) and Saito
2009 is explicitly no-redistribution. So this package ships ADAPTERS AND SPLIT ID
LISTS, never the data. Frozen splits reference mol_id/target_id; a user fetches the
source themselves. That is how TDC and MoleculeACE handle the same problem.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import labels as L
from .core import Dataset, dataset
# Re-exported: these were defined here before paths.py existed, and molor_folds and
# the tests import them from this module.
from .paths import DATA, MOLOR_RUNS, ROOT  # noqa: F401


@dataset("m2or")
def m2or(tier: str = "all", drop_mutants: bool = False) -> Dataset:
    """M2OR as MolOR's own loader reads it: 46,563 pairs, file order preserved.

    tier filters _DataQuality for BOTH train and test. Hladis et al. train on every
    tier and test on one; that asymmetry belongs to the split config, not here, so
    pass tier='all' and filter the test side in the runner if you want their protocol.
    Lalis Tab. 6: P(true positive | primary screen says positive) is 0.40, so a fold
    scored on primary labels is scored on ~60% wrong positives.
    """
    p = pd.read_csv(DATA / "M2OR_original_mol_OR_pairs.csv", sep=";")
    ann = pd.read_csv(DATA / "M2OR/seqs_with_annotations.csv", sep=";")
    if tier != "all":
        keep = [t.strip() for t in tier.split(",")]
        p = p[p._DataQuality.isin(keep)]
    if drop_mutants:
        mut = dict(zip(ann.seq_id, ann.Mutation.notna()))
        p = p[~p.seq_id.map(mut).fillna(False)]
    p = p.reset_index(drop=True)
    pairs = pd.DataFrame(dict(
        mol_id=p.mol_id.astype(str), target_id=p.seq_id.astype(str),
        y=L.apply("native_binary", p.Responsive), tier=p._DataQuality))
    mols = (p[["mol_id", "canonicalSMILES"]].drop_duplicates("mol_id")
            .rename(columns={"canonicalSMILES": "smiles"}))
    mols["mol_id"] = mols.mol_id.astype(str)
    tg = (p[["seq_id", "mutated_Sequence"]].drop_duplicates("seq_id")
          .rename(columns={"seq_id": "target_id", "mutated_Sequence": "sequence"}))
    tg["target_id"] = tg.target_id.astype(str)
    tg["kind"] = "receptor"
    tg["gene_id"] = tg.target_id.map(dict(zip(ann.seq_id.astype(str), ann.gene_id)))
    return Dataset(
        name=f"m2or[{tier}]", pairs=pairs, molecules=mols, targets=tg,
        target_kind="receptor", label_origin="binary", label_policy="native_binary",
        citation="Lalis et al., Nucleic Acids Res 2024;52(D1):D1370. doi:10.1093/nar/gkad886",
        notes="Licence not confirmed. Do not redistribute the pair table.")


@dataset("gslf")
def gslf(min_positives: int = 30) -> Dataset:
    """GoodScents + Leffingwell perceptual labels, molecule x descriptor.

    The targets are WORDS. They have no sequence, so Dataset.supports_target_cold is
    False and a receptor-cold split over them raises rather than returning something
    meaningless. What this dataset is for is the molecule-cold cell: it is where a
    perception model and a receptor model can be scored on the same question --
    'does this arm work on a molecule it has never seen' -- under the same floors.

    min_positives drops descriptors too rare to score (the convention behind the
    138-label curated version). Printed, not hidden.
    """
    w = pd.read_csv(DATA / "goodscents_leffingwell_all_percepts.csv",
                    low_memory=False)
    # A descriptor column is identified STRUCTURALLY -- numeric and 0/1 valued -- not
    # by excluding a list of known metadata names. The file carries IsomericSMILES,
    # Stimulus, IUPACName, name, CID and MolecularWeight; CID and MolecularWeight are
    # numeric and would pass a name-based filter, then pass a ">=30 positives" filter
    # on their raw magnitude, and enter the benchmark as descriptors. Structure
    # catches that; a name list silently would not.
    label_cols = [c for c in w.columns
                  if pd.api.types.is_numeric_dtype(w[c])
                  and set(pd.unique(w[c].dropna())) <= {0, 1, 0.0, 1.0}]
    counts = w[label_cols].sum()
    keep = counts[counts >= min_positives].index.tolist()
    print(f"  gslf: {len(label_cols)} descriptors -> {len(keep)} with >={min_positives} positives")
    w = w.drop_duplicates("IsomericSMILES").reset_index(drop=True)
    w["mol_id"] = "gslf_" + w.index.astype(str)
    long = w.melt(id_vars=["mol_id"], value_vars=keep,
                  var_name="target_id", value_name="y")
    # NaN is NOT a negative. GoodScents and Leffingwell have different descriptor
    # vocabularies, so a molecule from one source is unannotated -- not negative --
    # for the other's descriptors. 725,812 of 3,933,402 cells, over 3,637 of 5,862
    # molecules. Coercing them to 0 would invent negatives and inflate every AUC.
    n_na = int(long.y.isna().sum())
    long = long[long.y.notna()]
    print(f"  gslf: dropped {n_na} unannotated (molecule, descriptor) cells, "
          f"{len(long)} pairs remain")
    pairs = pd.DataFrame(dict(mol_id=long.mol_id.to_numpy(),
                              target_id=long.target_id.to_numpy(),
                              y=long.y.to_numpy().astype(int)))
    mols = (w[["mol_id", "IsomericSMILES"]].rename(columns={"IsomericSMILES": "smiles"})
            [lambda d: d.mol_id.isin(pairs.mol_id)].reset_index(drop=True))
    keep = sorted(set(pairs.target_id))
    tg = pd.DataFrame(dict(target_id=keep, kind="percept"))
    return Dataset(
        name=f"gslf[min{min_positives}]", pairs=pairs, molecules=mols, targets=tg,
        target_kind="percept", label_origin="binary", label_policy="native_binary",
        citation="Goodscents/Leffingwell, as distributed with Chithrananda et al., Cell Syst 2026",
        notes="Perceptual. target_cold and both_cold are UNDEFINED here by design.")


@dataset("gslf_openpom")
def gslf_openpom() -> Dataset:
    """GS-LF exactly as OpenPOM distributes it -- 4,983 molecules x 138 descriptors.

    WHY A SECOND GS-LF ADAPTER. `gslf` is our own build from the full
    GoodScents+Leffingwell merge: 5,862 molecules, and unannotated cells are DROPPED
    because the two sources use different descriptor vocabularies, so a blank means
    "this source did not annotate it", not "this molecule does not smell of that".
    OpenPOM's curated file has no blanks at all -- every unannotated cell is a 0.

    That is not a cosmetic difference. Their matrix contains roughly 725k invented
    negatives, and inventing negatives inflates AUROC. But every published number on
    this benchmark (OpenPOM 0.871-0.888, GraphNOSE 0.890, LR+MACCS 0.848, all MACRO
    AUROC) is measured on THEIR file. To put a floor under those numbers the floor has
    to be measured on the same file, blanks-as-zeros and all. That is what this is for.

    Use `gslf` to ask what is true. Use this to ask what their number sits on top of.

    Source: BioMachineLearning/openpom, curated_GS_LF_merged_4983.csv.
    """
    f = ROOT / "data_external/openpom_curated/curated_GS_LF_merged_4983.csv"
    if not f.exists():
        raise FileNotFoundError(
            f"{f} not found. Fetch it from "
            "https://raw.githubusercontent.com/BioMachineLearning/openpom/main/"
            "openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv")
    w = pd.read_csv(f)
    label_cols = [c for c in w.columns if c not in ("nonStereoSMILES", "descriptors")]
    w = w.drop_duplicates("nonStereoSMILES").reset_index(drop=True)
    w["mol_id"] = "pom_" + w.index.astype(str)
    long = w.melt(id_vars=["mol_id"], value_vars=label_cols,
                  var_name="target_id", value_name="y")
    n_na = int(long.y.isna().sum())
    long = long[long.y.notna()]
    print(f"  gslf_openpom: {len(w)} molecules x {len(label_cols)} descriptors, "
          f"{len(long)} pairs ({n_na} NaN dropped -- expect 0, their file has none)")
    pairs = pd.DataFrame(dict(mol_id=long.mol_id.to_numpy(),
                              target_id=long.target_id.to_numpy(),
                              y=long.y.to_numpy().astype(int)))
    mols = (w[["mol_id", "nonStereoSMILES"]].rename(columns={"nonStereoSMILES": "smiles"})
            [lambda d: d.mol_id.isin(pairs.mol_id)].reset_index(drop=True))
    tg = pd.DataFrame(dict(target_id=sorted(set(pairs.target_id)), kind="percept"))
    return Dataset(
        name="gslf_openpom", pairs=pairs, molecules=mols, targets=tg,
        target_kind="percept", label_origin="binary", label_policy="native_binary",
        citation="GoodScents/Leffingwell, curated set as distributed with OpenPOM "
                 "(Barsainyan et al.); blanks encoded as negatives by that curation",
        notes="Comparability build. Unannotated cells are 0 in this file, which is "
              "the convention every published GS-LF number uses. target_cold and "
              "both_cold are UNDEFINED: the targets are words.")


# --------------------------------------------------------------- not yet fetched
_PENDING = {
    "hallem": ("Hallem & Carlson 2006, Cell 125(1):143. 24 Drosophila ORs x 110 odorants, "
               "spike rates. Pyrfume archive `hallem_2006`. Label policy: delta_spikes @50."),
    "carey": ("Carey et al. 2010, Nature. 50 A. gambiae ORs x 110 odorants, spike rates. "
              "LORAX's main dataset -- fetching it is what makes our numbers comparable "
              "to theirs. Label policy: delta_spikes @50."),
    "m2ior": ("Geslin et al. 2026, m2ior.chemsensim.fr v1.0.3. 35,891 insect experiments in "
              "M2OR's schema, so the m2or adapter is nearly reusable. No DOI, no licence."),
    "mainland": ("Mainland et al. 2015, Sci Data 2:150002. 511 human ORs x 73 odorants, "
                 "luciferase. Pyrfume `mainland_2015`. Local copy at mainland_data/."),
}


def pending(name):
    raise NotImplementedError(f"{name} adapter not written yet.\n  {_PENDING[name]}")


for _n in _PENDING:
    dataset(_n)(lambda _n=_n, **kw: pending(_n))


def load(name: str, **kw) -> Dataset:
    from .core import DATASETS
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; have {sorted(DATASETS)}")
    return DATASETS[name](**kw)
