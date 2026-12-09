"""Dataset adapters. Each reads a source file and returns the common `Dataset` form.

An adapter reads, names its label policy and returns (molecule x target) pairs. It does
not filter or de-duplicate beyond what is stated in its docstring: anything that changes
what is scored is an argument, and the choice is recorded in the result rows.

The source files are not shipped. See docs/DATA.md.
"""
from __future__ import annotations

import pandas as pd

from . import labels as L
from . import paths
from .core import DATASETS, Dataset, dataset


@dataset("m2or")
def m2or(tier: str = "all", drop_mutants: bool = False) -> Dataset:
    """M2OR receptor-odorant pairs: 46,563 pairs, file order preserved.

    tier         keep only these assay tiers (comma separated: "ec50",
                 "primaryScreening", "secondaryScreening"); "all" keeps everything.
                 The filter applies to train and test alike. To train on every tier
                 and test on one, filter the test side in the runner instead.
    drop_mutants drop engineered receptor mutants.
    """
    p = pd.read_csv(paths.require(paths.M2OR_PAIRS), sep=";")
    ann = pd.read_csv(paths.require(paths.M2OR_ANNOTATIONS), sep=";")
    if tier != "all":
        keep = [t.strip() for t in tier.split(",")]
        p = p[p._DataQuality.isin(keep)]
    if drop_mutants:
        is_mutant = dict(zip(ann.seq_id, ann.Mutation.notna()))
        p = p[~p.seq_id.map(is_mutant).fillna(False)]
    p = p.reset_index(drop=True)

    pairs = pd.DataFrame(dict(
        mol_id=p.mol_id.astype(str), target_id=p.seq_id.astype(str),
        y=L.apply("native_binary", p.Responsive), tier=p._DataQuality))
    mols = (p[["mol_id", "canonicalSMILES"]].drop_duplicates("mol_id")
            .rename(columns={"canonicalSMILES": "smiles"}))
    mols["mol_id"] = mols.mol_id.astype(str)
    targets = (p[["seq_id", "mutated_Sequence"]].drop_duplicates("seq_id")
               .rename(columns={"seq_id": "target_id", "mutated_Sequence": "sequence"}))
    targets["target_id"] = targets.target_id.astype(str)
    targets["kind"] = "receptor"
    targets["gene_id"] = targets.target_id.map(
        dict(zip(ann.seq_id.astype(str), ann.gene_id)))
    return Dataset(
        name=f"m2or[{tier}]", pairs=pairs, molecules=mols, targets=targets,
        target_kind="receptor", label_origin="binary", label_policy="native_binary",
        citation="Lalis et al., Nucleic Acids Res 2024;52(D1):D1370. "
                 "doi:10.1093/nar/gkad886")


@dataset("gslf")
def gslf(min_positives: int = 30) -> Dataset:
    """GoodScents + Leffingwell perceptual labels, molecule x descriptor.

    Targets are words, so they have no sequence: `supports_target_cold` is False and
    the receptor-cold cells are undefined. The dataset enters the benchmark through the
    `random` and `molecule_cold` cells.

    Unannotated (molecule, descriptor) cells are dropped, not treated as negatives. The
    two sources use different descriptor vocabularies, so a blank means "this source did
    not annotate it". Compare `gslf_openpom`, which encodes blanks as 0.

    min_positives drops descriptors with fewer positives than this.
    """
    w = pd.read_csv(paths.require(paths.GSLF), low_memory=False)
    # Descriptor columns are found by structure (numeric, 0/1 valued), not by excluding
    # known metadata names: CID and MolecularWeight are numeric and would otherwise pass.
    label_cols = [c for c in w.columns
                  if pd.api.types.is_numeric_dtype(w[c])
                  and set(pd.unique(w[c].dropna())) <= {0, 1, 0.0, 1.0}]
    counts = w[label_cols].sum()
    keep = counts[counts >= min_positives].index.tolist()
    print(f"  gslf: {len(label_cols)} descriptors -> {len(keep)} "
          f"with >={min_positives} positives")
    w = w.drop_duplicates("IsomericSMILES").reset_index(drop=True)
    w = w.assign(mol_id="gslf_" + w.index.astype(str))
    long = w.melt(id_vars=["mol_id"], value_vars=keep, var_name="target_id", value_name="y")
    n_blank = int(long.y.isna().sum())
    long = long[long.y.notna()]
    print(f"  gslf: dropped {n_blank} unannotated cells, {len(long)} pairs remain")
    return _percept_dataset(
        name=f"gslf[min{min_positives}]", long=long, wide=w, smiles_col="IsomericSMILES",
        citation="GoodScents and Leffingwell, as distributed with Chithrananda et al., "
                 "Cell Syst 2026")


@dataset("gslf_openpom")
def gslf_openpom() -> Dataset:
    """GS-LF as OpenPOM distributes it: 4,983 molecules x 138 descriptors.

    OpenPOM's curated file has no blanks: every unannotated cell is 0. That inflates
    AUROC, but every published GS-LF number is measured on this file, so a floor that is
    comparable to them has to be measured on it too. Use `gslf` for the unbiased
    dataset and this one for comparability with published numbers.
    """
    w = pd.read_csv(paths.require(paths.GSLF_OPENPOM))
    label_cols = [c for c in w.columns if c not in ("nonStereoSMILES", "descriptors")]
    w = w.drop_duplicates("nonStereoSMILES").reset_index(drop=True)
    w = w.assign(mol_id="pom_" + w.index.astype(str))
    long = w.melt(id_vars=["mol_id"], value_vars=label_cols,
                  var_name="target_id", value_name="y")
    long = long[long.y.notna()]
    print(f"  gslf_openpom: {len(w)} molecules x {len(label_cols)} descriptors, "
          f"{len(long)} pairs")
    return _percept_dataset(
        name="gslf_openpom", long=long, wide=w, smiles_col="nonStereoSMILES",
        citation="GoodScents/Leffingwell curated set as distributed with OpenPOM "
                 "(Barsainyan et al.); unannotated cells are encoded as negatives")


def _percept_dataset(name: str, long: pd.DataFrame, wide: pd.DataFrame,
                     smiles_col: str, citation: str) -> Dataset:
    pairs = pd.DataFrame(dict(mol_id=long.mol_id.to_numpy(),
                              target_id=long.target_id.to_numpy(),
                              y=long.y.to_numpy().astype(int)))
    mols = (wide[["mol_id", smiles_col]].rename(columns={smiles_col: "smiles"})
            [lambda d: d.mol_id.isin(pairs.mol_id)].reset_index(drop=True))
    targets = pd.DataFrame(dict(target_id=sorted(set(pairs.target_id)), kind="percept"))
    return Dataset(
        name=name, pairs=pairs, molecules=mols, targets=targets,
        target_kind="percept", label_origin="binary", label_policy="native_binary",
        citation=citation,
        notes="Targets are words: target_cold and both_cold are undefined.")


# Adapters not yet written. Each entry says what the adapter will read.
_PENDING = {
    "hallem": "Hallem & Carlson 2006, Cell 125(1):143. 24 Drosophila ORs x 110 odorants, "
              "spike rates. Label policy: delta_spikes @50.",
    "carey": "Carey et al. 2010, Nature. 50 A. gambiae ORs x 110 odorants, spike rates. "
             "Label policy: delta_spikes @50.",
    "m2ior": "Geslin et al. 2026, m2ior.chemsensim.fr. 35,891 insect experiments in "
             "M2OR's schema.",
    "mainland": "Mainland et al. 2015, Sci Data 2:150002. 511 human ORs x 73 odorants, "
                "luciferase readout.",
}


def _not_written(name: str):
    raise NotImplementedError(f"the {name} adapter is not written yet: {_PENDING[name]}")


for _name in _PENDING:
    dataset(_name)(lambda _name=_name, **kw: _not_written(_name))


def load(name: str, **kw) -> Dataset:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; have {sorted(DATASETS)}")
    return DATASETS[name](**kw)
