"""Molecular featurisation of drug pairs using RDKit."""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors

RDLogger.DisableLog("rdApp.*")
N_BITS = 1024


def drug_vector(smiles: str) -> np.ndarray:
    """Morgan fingerprint (radius 2) + 6 physico-chemical descriptors."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(N_BITS + 6)
    fp = np.array(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=N_BITS), dtype=float)
    desc = np.array([
        Descriptors.MolWt(mol) / 500, Descriptors.MolLogP(mol) / 5, Descriptors.TPSA(mol) / 140,
        Descriptors.NumHDonors(mol) / 5, Descriptors.NumHAcceptors(mol) / 10,
        Descriptors.NumRotatableBonds(mol) / 10,
    ])
    return np.concatenate([fp, desc])


def pair_vector(smiles_a: str, smiles_b: str) -> np.ndarray:
    """Order-invariant pair features: element-wise sum and product."""
    a, b = drug_vector(smiles_a), drug_vector(smiles_b)
    return np.concatenate([a + b, a * b])
