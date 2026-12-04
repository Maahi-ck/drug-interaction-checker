# 💊 SafeRx — Structure-Aware Drug–Drug Interaction Prediction & Explanation

A multidisciplinary B.Tech major project spanning **machine learning, cheminformatics,
pharmacology, clinical medicine and software engineering**. SafeRx predicts the *specific
mechanism* of an interaction between any two drugs (86 interaction types), generalises to
drugs and molecules never seen in training, **explains** each prediction, and wraps it in a
patient-aware clinical decision-support web app.

> ⚠️ Educational project — **not for clinical use**.

**Live demo (runs in your browser):** https://claude.ai/artifact/FVWjXVm2L1QgfzakRRbAp4
· Full report: [`docs/REPORT.md`](docs/REPORT.md)

## Why this is more than a lookup table
Conventional interaction checkers only know pairs that have already been documented. SafeRx
learns from molecular structure, so it can:
- predict **what kind** of interaction occurs (not just yes/no) — e.g. *"the serum
  concentration of B increases"* vs *"increased risk of QTc prolongation"*;
- screen a **brand-new molecule** supplied as a SMILES string;
- **explain itself** — highlight the atoms that drove the prediction and show structurally
  similar documented cases;
- give **patient-specific** advice (renal, pregnancy, elderly, allergy).

## Dataset
DrugBank DDI via Therapeutics Data Commons — **191,798 directed interactions, 1,705 drugs,
86 mechanism types**. Drug names/synonyms resolved from PubChem. Severe class imbalance
(largest type is ~8,700× the smallest), so we report macro-F1 and per-class F1, not just accuracy.

## Models & results
Five models predict the 86-way interaction type. Two evaluation protocols: a standard
**random split**, and a strict **cold-drug split** where 20% of drugs are entirely unseen
(every test pair contains a new drug — the realistic "new drug" setting).

| Model | Split | Accuracy | Macro-F1 | Top-3 Acc | Cohen κ |
|---|---|--:|--:|--:|--:|
| Logistic regression | random | 0.888 | 0.801 | 0.989 | 0.867 |
| Random forest | random | 0.889 | 0.794 | 0.991 | 0.867 |
| DeepDDI-MLP | random | 0.966 | **0.909** | 0.997 | 0.960 |
| GIN (graph NN) | random | 0.937 | 0.795 | 0.994 | 0.926 |
| **SafeRx-Net (proposed)** | random | **0.969** | 0.882 | **0.997** | **0.964** |
| Logistic regression | cold | 0.645 | 0.487 | 0.880 | 0.558 |
| Random forest | cold | 0.701 | 0.575 | 0.890 | 0.629 |
| DeepDDI-MLP | cold | 0.698 | 0.597 | 0.870 | 0.633 |
| GIN (graph NN) | cold | 0.670 | 0.496 | 0.853 | 0.603 |
| **SafeRx-Net (proposed)** | cold | 0.692 | 0.532 | 0.875 | 0.626 |

**Takeaways.** SafeRx-Net wins the random split; on unseen drugs *all* models fall to ~0.65–0.70,
an honest result showing that structure-only generalisation to new drugs is genuinely hard.
Charts: [`docs/figures/`](docs/figures/).

**SafeRx-Net** = a Graph Isomorphism Network over the molecular graph **+** a fingerprint
encoder, fused per-drug by a learned gate, with a direction-aware pair head
`[h_a, h_b, h_a⊙h_b, h_a−h_b]`.

## Architecture
```
 Browser SPA (pair / regimen / drug explorer / benchmark / taxonomy / clinical rules)
        │ REST JSON
        ▼
 FastAPI ── app/predictor.py ──► SafeRx-Net checkpoint (PyTorch)
    │                        ├─► DrugBank ground-truth (directed) lookup
    │                        ├─► RDKit featuriser (also handles novel SMILES)
    │                        ├─► gradient×input atom attribution + analogue retrieval
    │                        └─► app/taxonomy.py (PK/PD, organ system, severity, monitoring)
    └── app/engine.py  curated 55-drug CYP450 + patient rules (v1)
```

## Project structure
```
backend/
  pipeline/   download.py · fetch_names.py (PubChem) · preprocess.py (features, graphs, splits)
  ml/         models.py (LogReg, DeepDDI, GIN, SafeRx-Net) · benchmark.py · analyze.py · train.py
  app/        predictor.py · taxonomy.py · engine.py · database.py · main.py (FastAPI)
  tests/      test_engine.py · test_v2.py   (22 tests)
frontend/     index.html · app.js · style.css   (multi-tab single-page app)
data/processed/   committed features, graphs, splits, drug names (regenerable)
docs/         REPORT.md · figures/
```

## Run locally
```bash
cd backend && pip install -r requirements.txt
```
The processed data and trained checkpoint are committed, so you can serve immediately:
```bash
uvicorn app.main:app --reload
```
Open http://localhost:8000 — interactive API docs at `/docs`. **Tests:** `pytest -q`.

### Reproduce the research from scratch
```bash
python -m pipeline.download        # fetch raw DrugBank DDI (~44 MB)
python -m pipeline.fetch_names     # map DrugBank IDs -> names via PubChem
python -m pipeline.preprocess      # features, molecular graphs, random & cold-drug splits
python -m ml.benchmark             # train & evaluate all 5 models on both splits
python -m ml.analyze               # regenerate figures and results table
```

## Deploy online (free)
**With Docker:** `docker compose up --build` → http://localhost:8000
**On Render:** sign in at render.com with GitHub → New → Blueprint → this repo (`render.yaml`).

## Key API endpoints
| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v2/search?q=` | Autocomplete over 1,705 drugs |
| GET | `/api/v2/drug/{name}` | Molecular profile, descriptors, Lipinski, common interaction types |
| POST | `/api/v2/pair` | Directed prediction + top-k types + explanation (atoms + analogues) |
| POST | `/api/v2/regimen` | Full medication-list review, risk score, organ-system burden, patient alerts |
| GET | `/api/v2/benchmark` | Model benchmark results |
| GET | `/api/v2/dataset` | Dataset stats + 86-type taxonomy |

Example:
```bash
curl -X POST localhost:8000/api/v2/pair -H 'Content-Type: application/json' \
  -d '{"a":"warfarin","b":"fluconazole","explain":true}'
```

## Future work
Relational GNN with protein targets/pathways (à la Decagon) to lift cold-drug performance;
focal loss / re-sampling for rare classes; confidence calibration; prospective clinical validation.

## Data sources & references
DrugBank (Wishart et al. 2018) · Therapeutics Data Commons (Huang et al. 2021) · PubChem ·
DeepDDI (Ryu et al., PNAS 2018) · GIN (Xu et al., ICLR 2019) · RDKit. Full list in the report.
