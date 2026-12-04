"""Benchmark all models on the DrugBank DDI multi-class task.

Usage:
  python -m ml.benchmark                       # all models, both splits
  python -m ml.benchmark --models saferx_net --splits random --epochs 5

Writes ml/results/<split>_<model>.json, ml/results/summary.csv and saves the best
checkpoint of the proposed model to ml/models/saferx_net_<split>.pt
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score

from ml.models import MODELS, BatchedGraphs

DATA = Path(__file__).resolve().parents[2] / "data" / "processed"
RES = Path(__file__).resolve().parent / "results"
CKPT = Path(__file__).resolve().parent / "models"
torch.set_num_threads(4)


def load():
    f = np.load(DATA / "features.npz")
    feats = torch.tensor(f["features"])
    inter = pd.read_csv(DATA / "interactions.csv")
    g = torch.load(DATA / "graphs.pt")
    return feats, inter, BatchedGraphs(g["graphs"]), g["atom_dim"], np.load(DATA / "splits.npz")


def metrics(y, prob):
    pred = prob.argmax(1)
    top3 = np.mean([yi in np.argsort(-p)[:3] for yi, p in zip(y, prob)])
    return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "weighted_f1": f1_score(y, pred, average="weighted"),
            "macro_precision": precision_score(y, pred, average="macro", zero_division=0),
            "macro_recall": recall_score(y, pred, average="macro", zero_division=0),
            "cohen_kappa": cohen_kappa_score(y, pred), "top3_accuracy": float(top3)}


def per_class_f1(y, prob, n):
    return f1_score(y, prob.argmax(1), average=None, labels=list(range(n)), zero_division=0).tolist()


@torch.no_grad()
def predict(model, feats, graphs, a, b, bs=4096):
    model.eval()
    out = []
    for i in range(0, len(a), bs):
        out.append(F.softmax(model(feats, a[i:i + bs], b[i:i + bs], graphs), 1))
    return torch.cat(out).numpy()


def train_neural(name, feats, inter, graphs, atom_dim, tr, va, te, epochs, n_classes, split):
    torch.manual_seed(42)
    model = MODELS[name](feat_dim=feats.shape[1], n_classes=n_classes, atom_dim=atom_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    A = torch.tensor(inter.head_idx.values)
    B = torch.tensor(inter.tail_idx.values)
    Y = torch.tensor(inter.type.values)
    bs = 1024 if model.uses_graph else 512
    best, best_state, history = -1, None, []
    for ep in range(epochs):
        model.train()
        perm = torch.tensor(tr)[torch.randperm(len(tr))]
        t0, tot = time.time(), 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(feats, A[idx], B[idx], graphs), Y[idx], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        pv = predict(model, feats, graphs, A[va], B[va])
        mv = metrics(Y[va].numpy(), pv)
        history.append({"epoch": ep + 1, "train_loss": tot / len(perm), "valid_acc": mv["accuracy"],
                        "valid_macro_f1": mv["macro_f1"], "seconds": time.time() - t0})
        print(f"  [{split}/{name}] ep{ep + 1} loss={tot / len(perm):.4f} val_acc={mv['accuracy']:.4f} "
              f"val_f1={mv['macro_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if mv["accuracy"] > best:
            best, best_state = mv["accuracy"], {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if name == "saferx_net":
        CKPT.mkdir(exist_ok=True)
        torch.save({"state": best_state, "feat_dim": feats.shape[1], "atom_dim": atom_dim,
                    "n_classes": n_classes}, CKPT / f"saferx_net_{split}.pt")
    pt = predict(model, feats, graphs, A[te], B[te])
    return pt, history, sum(p.numel() for p in model.parameters())


def train_rf(feats, inter, tr, te):
    """Random forest on MACCS + descriptors (compact features; trees struggle on 2k sparse bits)."""
    f = feats[:, 1024:].numpy()
    X = lambda idx: np.hstack([f[inter.head_idx.values[idx]], f[inter.tail_idx.values[idx]]])
    rf = RandomForestClassifier(n_estimators=150, n_jobs=4, random_state=42, min_samples_leaf=1)
    rf.fit(X(tr), inter.type.values[tr])
    prob = np.zeros((len(te), 86))
    prob[:, rf.classes_] = rf.predict_proba(X(te))
    return prob, [], sum(t.tree_.node_count for t in rf.estimators_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["logistic_regression", "random_forest", "deepddi_mlp", "gin", "saferx_net"])
    ap.add_argument("--splits", nargs="+", default=["random", "cold"])
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    feats, inter, graphs, atom_dim, sp = load()
    n_classes = int(inter.type.max()) + 1
    RES.mkdir(exist_ok=True)
    for split in args.splits:
        tr, va, te = sp[f"{split}_train"], sp[f"{split}_valid"], sp[f"{split}_test"]
        for name in args.models:
            t0 = time.time()
            if name == "random_forest":
                prob, hist, params = train_rf(feats, inter, tr, te)
            else:
                prob, hist, params = train_neural(name, feats, inter, graphs, atom_dim, tr, va, te,
                                                  args.epochs, n_classes, split)
            y = inter.type.values[te]
            res = {"model": name, "split": split, **metrics(y, prob), "params": int(params),
                   "train_minutes": round((time.time() - t0) / 60, 2), "history": hist,
                   "per_class_f1": per_class_f1(y, prob, n_classes)}
            (RES / f"{split}_{name}.json").write_text(json.dumps(res, indent=1))
            print(f"== {split}/{name}: acc={res['accuracy']:.4f} macroF1={res['macro_f1']:.4f} "
                  f"kappa={res['cohen_kappa']:.4f}", flush=True)
    rows = [{k: v for k, v in json.loads(p.read_text()).items() if k not in ("history", "per_class_f1")}
            for p in sorted(RES.glob("*_*.json"))]
    pd.DataFrame(rows).round(4).to_csv(RES / "summary.csv", index=False)


if __name__ == "__main__":
    main()
