"""Train the DDI prediction model.

Usage:
    python -m ml.train                 # train on built-in curated knowledge base
    python -m ml.train --tdc           # train on TDC DrugBank DDI dataset (needs `pip install PyTDC`)
"""
import argparse
import json
import random
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from app.knowledge import DRUGS, INTERACTIONS
from ml.features import pair_vector

MODEL_DIR = Path(__file__).resolve().parent / "models"


def curated_dataset(seed=42):
    known = {frozenset((a, b)) for a, b, *_ in INTERACTIONS}
    pos = [(a, b) for a, b, *_ in INTERACTIONS]
    neg_pool = [p for p in combinations(DRUGS, 2) if frozenset(p) not in known]
    random.Random(seed).shuffle(neg_pool)
    neg = neg_pool[: len(pos) * 2]
    pairs = pos + neg
    X = np.array([pair_vector(DRUGS[a]["smiles"], DRUGS[b]["smiles"]) for a, b in pairs])
    y = np.array([1] * len(pos) + [0] * len(neg))
    return X, y


def tdc_dataset(limit=20000, seed=42):
    from tdc.multi_pred import DDI  # optional dependency
    df = DDI(name="DrugBank").get_data().sample(n=limit, random_state=seed)
    smiles = list(set(df.Drug1) | set(df.Drug2))
    pos = list(zip(df.Drug1, df.Drug2))
    known = {frozenset(p) for p in pos}
    rng = random.Random(seed)
    neg = []
    while len(neg) < len(pos):
        p = tuple(rng.sample(smiles, 2))
        if frozenset(p) not in known:
            neg.append(p)
    X = np.array([pair_vector(a, b) for a, b in pos + neg])
    y = np.array([1] * len(pos) + [0] * len(neg))
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tdc", action="store_true")
    args = ap.parse_args()

    X, y = tdc_dataset() if args.tdc else curated_dataset()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    metrics = {
        "dataset": "TDC-DrugBank" if args.tdc else "curated",
        "n_samples": int(len(y)),
        "roc_auc": round(float(roc_auc_score(yte, prob)), 3),
        "accuracy": round(float(accuracy_score(yte, prob > 0.5)), 3),
        "f1": round(float(f1_score(yte, prob > 0.5)), 3),
    }
    model.fit(X, y)  # refit on all data for deployment
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "ddi_rf.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
