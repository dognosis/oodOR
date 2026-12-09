"""Molecular featurisers."""
from __future__ import annotations

import numpy as np

PHYSCHEM = ["heavy_atoms", "logp", "tpsa", "rotatable_bonds", "hbd", "hba", "aromatic_rings"]


def ecfp(smiles, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """Morgan (ECFP4 by default) bit vectors, one row per SMILES.

    A SMILES that fails to parse gets an all-zero row rather than raising, so one bad
    structure cannot abort a run.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            out[i] = gen.GetFingerprintAsNumPy(mol)
    return out


def physchem(smiles) -> np.ndarray:
    """Seven RDKit descriptors (see PHYSCHEM); NaN for a SMILES that fails to parse."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    descriptors = [
        lambda m: m.GetNumHeavyAtoms(),
        Crippen.MolLogP,
        rdMolDescriptors.CalcTPSA,
        rdMolDescriptors.CalcNumRotatableBonds,
        rdMolDescriptors.CalcNumHBD,
        rdMolDescriptors.CalcNumHBA,
        rdMolDescriptors.CalcNumAromaticRings,
    ]
    out = np.full((len(smiles), len(descriptors)), np.nan)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            out[i] = [f(mol) for f in descriptors]
    return out
