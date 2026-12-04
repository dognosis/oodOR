"""Featurisers. Each is cached per dataset so a 14-fold sweep pays for it once.

Deliberately version-tolerant: the env that can run MolOR is pinned to rdkit 2023.03,
which predates rdFingerprintGenerator's numpy path, so ECFP goes through the classic
AllChem call that exists in every rdkit since 2018.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import CACHE, CONG, M2OR_RECEPTORS, POC60, ESM_SOURCE  # noqa: F401

PHYSCHEM = ["heavy_atoms", "logp", "tpsa", "rotatable_bonds", "hbd", "hba", "aromatic_rings"]


def ecfp(smiles, radius=2, n_bits=2048) -> np.ndarray:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    out = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            continue
        arr = np.zeros((n_bits,), dtype=np.int8)
        DataStructs.ConvertToNumpyArray(
            AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits), arr)
        out[i] = arr
    return out


def physchem(smiles) -> np.ndarray:
    """The 7 RDKit descriptors the existing receptor-blind baselines use, unchanged,
    so numbers from olfbench and from molOR/runs/ are directly comparable."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    fns = [lambda m: m.GetNumHeavyAtoms(), Crippen.MolLogP, rdMolDescriptors.CalcTPSA,
           rdMolDescriptors.CalcNumRotatableBonds, rdMolDescriptors.CalcNumHBD,
           rdMolDescriptors.CalcNumHBA, rdMolDescriptors.CalcNumAromaticRings]
    out = np.full((len(smiles), len(fns)), np.nan)
    for i, smi in enumerate(smiles):
        m = Chem.MolFromSmiles(str(smi))
        if m is not None:
            out[i] = [f(m) for f in fns]
    return out


def esm_mean(target_ids, sequences, source=None) -> np.ndarray:
    """Mean-pooled ESM-650M embedding per target, 1280-d.

    The on-disk per-residue tensor is 6.7 GB; this pools it once to ~6 MB and caches
    that. Raises with an explicit message if the tensor is absent rather than silently
    degrading to a weaker receptor representation -- a receptor arm that quietly loses
    its features would show up as 'sequence buys nothing', which is the exact claim
    this benchmark exists to test.
    """
    f = CACHE / "esm650m_mean.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        idx = {k: i for i, k in enumerate(z["ids"])}
        missing = [t for t in target_ids if str(t) not in idx]
        if missing:
            raise KeyError(f"{len(missing)} targets absent from the cached ESM pool, "
                           f"e.g. {missing[:3]}. Delete {f} and rebuild.")
        return z["emb"][[idx[str(t)] for t in target_ids]]
    raise FileNotFoundError(
        f"{f} not built. Run: python -m olfbench.build_esm --source "
        f"{source or ESM_SOURCE}")


# --------------------------------------------------------------- pocket chemistry
# POC60, CONG and M2OR_RECEPTORS come from paths.py; each has its own env override.


def grantham(target_ids, sequences) -> pd.DataFrame:
    """Per-position pocket chemistry: 58 binding residues x volume/composition/polarity.

    This is the arm the earlier receptor work used, ported so it sits in the same table
    as every other arm instead of in a separate document.

    COVERAGE IS PARTIAL AND THAT IS NOT HIDDEN. The poc60 table holds 611 wild-type
    receptors, matched to M2OR by EXACT sequence. 892 of M2OR's 1,237 sequences match;
    the rest -- engineered mutants and receptors absent from poc60 -- get an all-NaN
    row. HistGradientBoosting treats NaN as missing natively, so an uncovered receptor
    makes this arm fall back to ligand-only chemistry for that pair rather than
    excluding it. Every arm therefore stays on the SAME held pairs, which is the whole
    point of the fold contract. The consequence to state in any write-up: this arm's
    advantage, if any, can only come from the ~72% of sequences it actually sees.
    """
    import sys
    if not POC60.exists():
        raise FileNotFoundError(
            f"poc60 tables absent at {POC60}. The grantham arm needs "
            "poc60_residues_611.csv and poc60_features_611.csv; run the pocket_transfer "
            "pipeline or drop this arm. Not degrading to zeros -- a silently empty "
            "receptor block would make the arm look like lig_only and score as if that "
            "were a finding.")
    sys.path.insert(0, str(CONG))
    import exp_head_to_head as h2h

    res = pd.read_csv(POC60 / "poc60_residues_611.csv")
    pk = pd.read_csv(POC60 / "poc60_features_611.csv")
    _, wanted, _ = h2h.poc60_columns()
    residues = {r["receptor_key"]: {bw: r[bw] for bw in wanted}
                for r in res.to_dict("records")}
    _, R_gr = h2h.receptor_tables(residues)
    rec = pd.read_csv(M2OR_RECEPTORS, sep=";")
    key_seq = pk.set_index("receptor_key").main_receptors_id.map(
        dict(zip(rec.id, rec.sequence)))
    seq_key = {s: k for k, s in key_seq.items() if isinstance(s, str)}

    keys = [seq_key.get(s) for s in sequences]
    out = pd.DataFrame(np.nan, index=list(target_ids), columns=R_gr.columns, dtype=float)
    for tid, k in zip(target_ids, keys):
        if k is not None and k in R_gr.index:
            out.loc[tid] = R_gr.loc[k].to_numpy(dtype=float)
    cov = out.notna().any(axis=1).mean()
    print(f"  grantham: {out.notna().any(axis=1).sum()}/{len(out)} targets covered "
          f"({cov:.1%}), {out.shape[1]} columns")
    return out
