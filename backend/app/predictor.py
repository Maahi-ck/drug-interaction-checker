"""SafeRx-Net inference service over the full DrugBank DDI dataset.

Capabilities
  - search 1,705 drugs by name / synonym / DrugBank ID
  - documented interaction lookup (DrugBank ground truth, directed)
  - top-k interaction-type prediction for any pair, in both directions
  - novel molecules: any valid SMILES can be screened against the database
  - explanation: gradient x input atom attribution (which substructures drove the
    prediction), rendered as an RDKit SVG heat-map, plus nearest documented analogues
  - regimen analysis: all ordered pairs, organ-system burden and polypharmacy risk score
"""
import difflib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Draw
from rdkit.Chem.Draw import rdMolDraw2D

from ml.models import BatchedGraphs, SafeRxNet
from pipeline.preprocess import DESCRIPTORS, fingerprint, mol_graph

from .taxonomy import describe

DATA = Path(__file__).resolve().parents[2] / "data" / "processed"
import os
CKPT = Path(os.environ.get("SAFERX_CKPT", Path(__file__).resolve().parents[1] / "ml" / "models" / "saferx_net_random.pt"))
SEV_W = {"major": 3.0, "moderate": 1.5, "minor": 0.5}


class Predictor:
    def __init__(self):
        self.drugs = pd.read_csv(DATA / "drugs.csv")
        names = json.loads((DATA / "drug_names.json").read_text())
        self.drugs["name"] = [(names.get(i) or {}).get("name", i) for i in self.drugs.drug_id]
        self.drugs["synonyms"] = [(names.get(i) or {}).get("synonyms", []) for i in self.drugs.drug_id]
        self.types = {int(k): v for k, v in json.loads((DATA / "types.json").read_text()).items()}
        inter = pd.read_csv(DATA / "interactions.csv")
        self.known = {(h, t): y for h, t, y in inter.itertuples(index=False)}
        self.degree = np.bincount(np.r_[inter.head_idx, inter.tail_idx], minlength=len(self.drugs))
        self.partners = inter
        self.feats = torch.tensor(np.load(DATA / "features.npz")["features"])
        self.graphs = torch.load(DATA / "graphs.pt")["graphs"]
        desc = self.drugs[list(DESCRIPTORS)].values
        self.desc_mu, self.desc_sd = desc.mean(0), desc.std(0) + 1e-8
        self.fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024)
                    for s in self.drugs.smiles]
        self.lookup = {}
        for r in self.drugs.itertuples():
            for key in [r.name, r.drug_id.lower(), *r.synonyms]:
                self.lookup.setdefault(key.lower(), r.idx)
        self.model = None
        if CKPT.exists():
            ck = torch.load(CKPT)
            self.model = SafeRxNet(ck["feat_dim"], ck["n_classes"], ck["atom_dim"])
            self.model.load_state_dict(ck["state"])
            self.model.eval()

    # ---------------- drug registry ----------------
    def resolve(self, query: str):
        """Name, synonym, DrugBank ID -> idx. Returns None if not found."""
        return self.lookup.get(query.strip().lower())

    def search(self, q: str, limit=10):
        q = q.strip().lower()
        if not q:
            return []
        hits = [k for k in self.lookup if k.startswith(q)]
        hits += [k for k in self.lookup if q in k and k not in hits]
        if len(hits) < limit:
            hits += [k for k in difflib.get_close_matches(q, self.lookup, n=limit, cutoff=0.75) if k not in hits]
        seen, out = set(), []
        for h in hits:
            i = self.lookup[h]
            if i not in seen:
                seen.add(i)
                out.append(self.card(i, matched=h))
            if len(out) >= limit:
                break
        return out

    def card(self, i, matched=None):
        r = self.drugs.iloc[i]
        return {"idx": int(i), "drug_id": r.drug_id, "name": r["name"], "matched": matched,
                "known_interactions": int(self.degree[i])}

    def profile(self, i):
        r = self.drugs.iloc[i]
        d = {k: round(float(r[k]), 3) for k in DESCRIPTORS}
        lipinski = {"MW <= 500": d["mol_wt"] <= 500, "LogP <= 5": d["logp"] <= 5,
                    "H-bond donors <= 5": d["h_donors"] <= 5, "H-bond acceptors <= 10": d["h_acceptors"] <= 10}
        sub = self.partners[(self.partners.head_idx == i) | (self.partners.tail_idx == i)]
        top = sub.type.value_counts().head(5)
        return {**self.card(i), "smiles": r.smiles, "synonyms": r.synonyms[:8], "descriptors": d,
                "lipinski": lipinski, "lipinski_violations": sum(not v for v in lipinski.values()),
                "top_interaction_types": [{"type": int(t), "count": int(c), **describe(int(t)),
                                           "text": self.render(int(t), r["name"] if self._is_head(i, int(t)) else "another drug", "another drug" if self._is_head(i, int(t)) else r["name"])} for t, c in top.items()],
                "structure_svg": self.svg(Chem.MolFromSmiles(r.smiles))}

    def _is_head(self, i, t):
        sub = self.partners[self.partners.type == t]
        return (sub.head_idx == i).sum() >= (sub.tail_idx == i).sum()

    # ---------------- molecule handling ----------------
    def featurise_smiles(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError("Invalid SMILES")
        fp, mk = fingerprint(mol)
        d = (np.array([f(mol) for f in DESCRIPTORS.values()]) - self.desc_mu) / self.desc_sd
        feat = torch.tensor(np.hstack([fp, mk, d]), dtype=torch.float32)
        return mol, feat, mol_graph(mol)

    def _entity(self, x):
        """x is a drug idx (int) or {'smiles':..., 'name':...} for a novel molecule."""
        if isinstance(x, (int, np.integer)):
            r = self.drugs.iloc[int(x)]
            return {"name": r["name"], "drug_id": r.drug_id, "idx": int(x), "mol": Chem.MolFromSmiles(r.smiles),
                    "feat": self.feats[int(x)], "graph": self.graphs[int(x)], "fp": self.fps[int(x)]}
        mol, feat, graph = self.featurise_smiles(x["smiles"])
        return {"name": x.get("name") or "novel compound", "drug_id": None, "idx": None, "mol": mol,
                "feat": feat, "graph": graph, "fp": AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)}

    def _logits(self, ea, eb, track_atoms=False):
        g = BatchedGraphs([ea["graph"], eb["graph"]])
        x = g.x.clone().requires_grad_(track_atoms)
        feats = torch.stack([ea["feat"], eb["feat"]])
        h = self.model.drug_embeddings(feats, g, x)
        zero = torch.tensor([0])
        one = torch.tensor([1])
        return self.model.head(torch.cat([h[zero], h[one], h[zero] * h[one], h[zero] - h[one]], 1))[0], x, g

    # ---------------- prediction ----------------
    def render(self, t, a_name, b_name):
        return self.types[t].replace("#Drug1", a_name).replace("#Drug2", b_name)

    def predict_pair(self, a, b, k=3, explain=False):
        ea, eb = self._entity(a), self._entity(b)
        out = {"drug_a": {k2: ea[k2] for k2 in ("name", "drug_id", "idx")},
               "drug_b": {k2: eb[k2] for k2 in ("name", "drug_id", "idx")}, "directions": []}
        for x, y in ((ea, eb), (eb, ea)):
            d = {"perpetrator": x["name"], "victim": y["name"], "documented": None, "predictions": []}
            if x["idx"] is not None and y["idx"] is not None and (x["idx"], y["idx"]) in self.known:
                t = self.known[(x["idx"], y["idx"])]
                d["documented"] = {"type": t, "text": self.render(t, x["name"], y["name"]), **describe(t),
                                   "source": "DrugBank"}
            if self.model is not None:
                with torch.no_grad():
                    p = F.softmax(self._logits(x, y)[0], 0).numpy()
                for t in np.argsort(-p)[:k]:
                    d["predictions"].append({"type": int(t), "probability": round(float(p[t]), 4),
                                             "text": self.render(int(t), x["name"], y["name"]), **describe(int(t))})
            out["directions"].append(d)
        if explain and self.model is not None:
            out["explanation"] = self.explain(ea, eb)
        return out

    def explain(self, ea, eb):
        """Gradient x input attribution of the top predicted class onto atoms of both drugs."""
        self.model.zero_grad()
        logits, x, g = self._logits(ea, eb, track_atoms=True)
        t = int(logits.argmax())
        logits[t].backward()
        attr = (x.grad * x).sum(1).detach().numpy()
        res = {"type": t, "text": self.render(t, ea["name"], eb["name"])}
        for key, e, gid in (("drug_a", ea, 0), ("drug_b", eb, 1)):
            w = attr[(g.batch == gid).numpy()]
            w = w / (np.abs(w).max() + 1e-9)
            top = np.argsort(-w)[:5]
            res[key] = {"name": e["name"], "heatmap_svg": self.svg(e["mol"], w),
                        "top_atoms": [{"atom": int(i), "symbol": e["mol"].GetAtomWithIdx(int(i)).GetSymbol(),
                                       "weight": round(float(w[i]), 3)} for i in top]}
        res["analogues"] = self.analogues(ea, eb, t)
        return res

    def analogues(self, ea, eb, t, n=5):
        """Documented pairs of the same type whose perpetrator is structurally similar to A
        and whose victim is B (or similar to B) - case-based evidence for the prediction."""
        sims_a = np.array(DataStructs.BulkTanimotoSimilarity(ea["fp"], self.fps))
        sims_b = np.array(DataStructs.BulkTanimotoSimilarity(eb["fp"], self.fps))
        same = self.partners[self.partners.type == t]
        score = sims_a[same.head_idx.values] * sims_b[same.tail_idx.values]
        out = []
        for j in np.argsort(-score)[:n]:
            h, tl = int(same.head_idx.values[j]), int(same.tail_idx.values[j])
            out.append({"perpetrator": self.drugs["name"][h], "victim": self.drugs["name"][tl],
                        "similarity_a": round(float(sims_a[h]), 3), "similarity_b": round(float(sims_b[tl]), 3)})
        return out

    def regimen(self, items):
        """Analyse a full medication list (idx ints or {'smiles'} dicts)."""
        ents = [self._entity(x) for x in items]
        findings, systems = [], {}
        for i, x in enumerate(ents):
            for j, y in enumerate(ents):
                if i == j:
                    continue
                f = None
                if x["idx"] is not None and y["idx"] is not None and (x["idx"], y["idx"]) in self.known:
                    t = self.known[(x["idx"], y["idx"])]
                    f = {"type": t, "probability": 1.0, "source": "DrugBank (documented)"}
                elif self.model is not None:
                    with torch.no_grad():
                        p = F.softmax(self._logits(x, y)[0], 0).numpy()
                    t = int(p.argmax())
                    f = {"type": t, "probability": round(float(p[t]), 4), "source": "SafeRx-Net prediction"}
                if f is None:
                    continue
                f.update(perpetrator=x["name"], victim=y["name"], text=self.render(f["type"], x["name"], y["name"]),
                         **describe(f["type"]))
                findings.append(f)
        # only keep predicted findings that are reasonably confident
        findings = [f for f in findings if f["probability"] >= 0.5]
        for f in findings:
            systems[f["system"]] = systems.get(f["system"], 0) + SEV_W[f["severity"]] * f["probability"]
        score = sum(SEV_W[f["severity"]] * f["probability"] for f in findings)
        n = len(ents)
        level = "high" if any(f["severity"] == "major" for f in findings) or score >= 6 else \
            "moderate" if score >= 2 else "low" if findings else "none"
        findings.sort(key=lambda f: (-SEV_W[f["severity"]], -f["probability"]))
        return {"n_drugs": n, "pairs_checked": n * (n - 1), "risk_score": round(score, 2), "risk_level": level,
                "polypharmacy": n >= 5, "system_burden": dict(sorted(systems.items(), key=lambda kv: -kv[1])),
                "findings": findings}

    # ---------------- drawing ----------------
    @staticmethod
    def svg(mol, weights=None, size=(360, 260)):
        d = rdMolDraw2D.MolDraw2DSVG(*size)
        opts = d.drawOptions()
        opts.clearBackground = False
        opts.addAtomIndices = False
        if weights is None:
            d.DrawMolecule(mol)
        else:
            colors, radii = {}, {}
            for i, w in enumerate(weights):
                w = float(w)
                if w > 0.15:
                    colors[i] = (0.85, 0.18, 0.13, float(min(1.0, 0.25 + w)))
                    radii[i] = 0.3 + 0.3 * w
                elif w < -0.15:
                    colors[i] = (0.0, 0.45, 0.85, float(min(1.0, 0.25 - w)))
                    radii[i] = 0.3 - 0.3 * w
            d.DrawMolecule(mol, highlightAtoms=list(colors), highlightAtomColors=colors, highlightAtomRadii=radii,
                           highlightBonds=[])
        d.FinishDrawing()
        return d.GetDrawingText().replace("<?xml version='1.0' encoding='iso-8859-1'?>\n", "")


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor()


_ = Draw  # keep import for RDKit drawing backends
