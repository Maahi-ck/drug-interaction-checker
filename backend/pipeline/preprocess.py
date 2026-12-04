"""Build the processed dataset from the raw TDC DrugBank DDI file.

Outputs (data/processed/):
  drugs.csv            drug_id, idx, canonical SMILES, physico-chemical descriptors
  interactions.csv     head_idx, tail_idx, type (0..85)
  types.json           86 interaction-type templates ("#Drug1 may increase ... #Drug2")
  features.npz         per-drug Morgan(1024) | MACCS(167) | 12 scaled descriptors
  graphs.pt            per-drug molecular graph (atom features, edge index)
  splits.npz           random split + cold-drug split (train/valid/test indices)

Interactions are directed: "#Drug1 increases the X of #Drug2", so (a,b) != (b,a).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, MACCSkeys, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2] / "data"
OUT = ROOT / "processed"
SEED = 42

DESCRIPTORS = {
    "mol_wt": Descriptors.MolWt, "logp": Crippen.MolLogP, "tpsa": rdMolDescriptors.CalcTPSA,
    "h_donors": Lipinski.NumHDonors, "h_acceptors": Lipinski.NumHAcceptors,
    "rot_bonds": Lipinski.NumRotatableBonds, "rings": rdMolDescriptors.CalcNumRings,
    "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings, "heavy_atoms": Lipinski.HeavyAtomCount,
    "frac_csp3": rdMolDescriptors.CalcFractionCSP3, "charge": lambda m: Chem.GetFormalCharge(m),
    "qed": lambda m: __import__("rdkit.Chem.QED", fromlist=["qed"]).qed(m),
}

# ---------- atom featurisation for the graph neural network ----------
ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se", "Na", "K", "Ca", "Fe", "Pt", "Gd", "Ti", "Zn", "other"]
HYBRID = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
          Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]


def one_hot(x, choices):
    v = [0.0] * len(choices)
    v[choices.index(x) if x in choices else len(choices) - 1] = 1.0
    return v


def atom_features(a):
    return (one_hot(a.GetSymbol(), ELEMENTS)
            + one_hot(a.GetDegree(), [0, 1, 2, 3, 4, 5, 6])
            + one_hot(a.GetTotalNumHs(), [0, 1, 2, 3, 4])
            + one_hot(a.GetHybridization(), HYBRID + ["other"])
            + one_hot(a.GetFormalCharge(), [-1, 0, 1, "other"])
            + [float(a.GetIsAromatic()), float(a.IsInRing()), a.GetMass() / 100])


ATOM_DIM = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))


def mol_graph(mol):
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    src, dst = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]
        dst += [j, i]
    return {"x": x, "edge_index": torch.tensor([src, dst], dtype=torch.long)}


def fingerprint(mol):
    fp = np.zeros(1024)
    DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024), fp)
    maccs = np.zeros(167)
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), maccs)
    return fp, maccs


def cold_drug_split(df, n_drugs, rng, frac=0.2):
    """Hold out 20% of drugs. Train = pairs of seen drugs only.
    Test pairs contain >=1 unseen drug (inductive / 'new drug' setting)."""
    drugs = rng.permutation(n_drugs)
    unseen = set(drugs[: int(frac * n_drugs)].tolist())
    has_unseen = df.head_idx.isin(unseen) | df.tail_idx.isin(unseen)
    train = np.where(~has_unseen)[0]
    held = rng.permutation(np.where(has_unseen)[0])
    return train, held[: len(held) // 2], held[len(held) // 2:], sorted(unseen)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(ROOT / "raw" / "drugbank_ddi.tab", sep="\t")
    smiles = {**dict(zip(raw.ID1, raw.X1)), **dict(zip(raw.ID2, raw.X2))}

    rows, graphs, fps, maccs, descs = [], [], [], [], []
    for dbid in sorted(smiles):
        mol = Chem.MolFromSmiles(smiles[dbid])
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        fp, mk = fingerprint(mol)
        d = {k: float(f(mol)) for k, f in DESCRIPTORS.items()}
        rows.append({"drug_id": dbid, "idx": len(rows), "smiles": Chem.MolToSmiles(mol), **d})
        graphs.append(mol_graph(mol))
        fps.append(fp)
        maccs.append(mk)
        descs.append(list(d.values()))
    drugs = pd.DataFrame(rows)
    idx = dict(zip(drugs.drug_id, drugs.idx))

    desc = np.array(descs)
    desc = (desc - desc.mean(0)) / (desc.std(0) + 1e-8)
    features = np.hstack([np.array(fps), np.array(maccs), desc]).astype(np.float32)

    df = raw[raw.ID1.isin(idx) & raw.ID2.isin(idx)].copy()
    df = df.drop_duplicates(["ID1", "ID2", "Y"])
    inter = pd.DataFrame({"head_idx": df.ID1.map(idx).values, "tail_idx": df.ID2.map(idx).values,
                          "type": df.Y.values - 1})
    types = {int(k) - 1: v for k, v in df.groupby("Y").Map.first().items()}

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(inter))
    n_tr, n_va = int(0.8 * len(perm)), int(0.1 * len(perm))
    c_tr, c_va, c_te, unseen = cold_drug_split(inter, len(drugs), rng)

    drugs.to_csv(OUT / "drugs.csv", index=False)
    inter.to_csv(OUT / "interactions.csv", index=False)
    (OUT / "types.json").write_text(json.dumps(types, indent=1))
    np.savez_compressed(OUT / "features.npz", features=features, morgan_end=1024, maccs_end=1191)
    torch.save({"graphs": graphs, "atom_dim": ATOM_DIM}, OUT / "graphs.pt")
    np.savez(OUT / "splits.npz", random_train=perm[:n_tr], random_valid=perm[n_tr:n_tr + n_va],
             random_test=perm[n_tr + n_va:], cold_train=c_tr, cold_valid=c_va, cold_test=c_te,
             cold_unseen_drugs=np.array(unseen))
    print(f"drugs={len(drugs)} interactions={len(inter)} types={len(types)} feat_dim={features.shape[1]} "
          f"atom_dim={ATOM_DIM}\nrandom: {n_tr}/{n_va}/{len(perm) - n_tr - n_va}  "
          f"cold-drug: {len(c_tr)}/{len(c_va)}/{len(c_te)} ({len(unseen)} unseen drugs)")


if __name__ == "__main__":
    main()
