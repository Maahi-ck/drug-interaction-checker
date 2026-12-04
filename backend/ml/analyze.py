"""Generate figures and a results table from the benchmark output.

Writes to docs/figures/:
  accuracy_by_split.svg   grouped bar chart of accuracy (random vs cold-drug)
  training_curves.svg     validation accuracy per epoch for neural models
  per_class_f1.svg        SafeRx-Net macro-F1 per interaction type vs support
  results_table.md        markdown table for the report
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
FIG = Path(__file__).resolve().parents[2] / "docs" / "figures"
LABELS = {"logistic_regression": "LogReg", "random_forest": "RandomForest", "deepddi_mlp": "DeepDDI-MLP",
          "gin": "GIN", "saferx_net": "SafeRx-Net"}
ORDER = list(LABELS)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})


def load():
    return {p.stem: json.loads(p.read_text()) for p in RES.glob("*_*.json")}


def accuracy_chart(R):
    splits = ["random", "cold"]
    models = [m for m in ORDER if f"random_{m}" in R]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.38
    for i, sp in enumerate(splits):
        vals = [R.get(f"{sp}_{m}", {}).get("accuracy", 0) for m in models]
        xs = [j + (i - 0.5) * w for j in range(len(models))]
        bars = ax.bar(xs, vals, w, label="Random split" if sp == "random" else "Cold-drug split",
                      color="#00a862" if sp == "random" else "#1d6fd8")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + w / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([LABELS[m] for m in models])
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("DDI type prediction accuracy (86 classes)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "accuracy_by_split.svg")
    plt.close(fig)


def training_curves(R):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for m in ["deepddi_mlp", "gin", "saferx_net"]:
        r = R.get(f"random_{m}")
        if r and r.get("history"):
            ep = [h["epoch"] for h in r["history"]]
            ax.plot(ep, [h["valid_acc"] for h in r["history"]], marker="o", ms=3, label=LABELS[m])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Training curves (random split)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.svg")
    plt.close(fig)


def per_class(R):
    r = R.get("random_saferx_net") or R.get("random_deepddi_mlp")
    if not r or "per_class_f1" not in r:
        return
    types = json.loads((Path(__file__).resolve().parents[2] / "data" / "processed" / "types.json").read_text())
    import pandas as pd
    inter = pd.read_csv(Path(__file__).resolve().parents[2] / "data" / "processed" / "interactions.csv")
    support = inter.type.value_counts().to_dict()
    f1 = r["per_class_f1"]
    xs = [support.get(i, 0) for i in range(len(f1))]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.scatter(xs, f1, s=18, color="#00a862", alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("Training pairs for the class (log scale)")
    ax.set_ylabel("Per-class F1")
    ax.set_title(f"{LABELS[r['model']]}: per-type F1 vs class support")
    fig.tight_layout()
    fig.savefig(FIG / "per_class_f1.svg")
    plt.close(fig)


def table(R):
    lines = ["| Model | Split | Accuracy | Macro-F1 | Top-3 Acc | Cohen κ | Params | Train (min) |",
             "|---|---|--:|--:|--:|--:|--:|--:|"]
    for sp in ["random", "cold"]:
        for m in ORDER:
            r = R.get(f"{sp}_{m}")
            if r:
                lines.append(f"| {LABELS[m]} | {sp} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
                             f"{r['top3_accuracy']:.4f} | {r['cohen_kappa']:.4f} | {r['params']:,} | {r['train_minutes']} |")
    (FIG / "results_table.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    R = load()
    if not R:
        print("No results yet.")
        return
    accuracy_chart(R)
    training_curves(R)
    per_class(R)
    table(R)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
