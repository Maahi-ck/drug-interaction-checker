# 💊 SafeRx — AI-Assisted Drug–Drug Interaction Checker

A multidisciplinary project combining **Computer Science, Machine Learning, Chemistry (cheminformatics), Pharmacology and Clinical Medicine**.
A clinician enters a patient's medicines and details; SafeRx detects harmful drug–drug interactions (DDIs), explains the mechanism, applies patient-specific safety rules and suggests safer alternatives.

> ⚠️ Educational project — not for real clinical decision-making.

## Features
| Layer | What it does | Discipline |
|---|---|---|
| Curated knowledge base | ~55 drugs, 70+ documented DDIs with severity, mechanism, management | Pharmacology |
| CYP450 mechanistic inference | Flags pairs where drug A inhibits/induces the enzyme that metabolises drug B | Biochemistry |
| ML prediction | Random Forest on RDKit Morgan fingerprints + descriptors scores unseen pairs | AI/ML, Chemistry |
| Patient rules | Renal dosing (eGFR), pregnancy category, Beers criteria (≥65 y), allergy-class matching | Clinical medicine |
| Safer alternatives | Proposes substitutes that do not interact with the rest of the regimen | Pharmacy |
| Network visualisation | Interactive D3 force graph of the interaction network | Data science |
| History | Saves checks to SQLite (audit trail) | Software engg. |

## Architecture
```
 Browser (HTML/JS + D3)
        │  REST/JSON
        ▼
 FastAPI  ──► engine.py ──► 1. curated DB (knowledge.py)
   │                    ├─► 2. CYP450 inference
   │                    ├─► 3. ML model (ml/models/ddi_rf.joblib)
   │                    └─► 4. patient rules
   └──► SQLite (prescription history)
```

## Project structure
```
backend/
  app/knowledge.py   drug data, SMILES, CYP profiles, interactions
  app/engine.py      interaction engine
  app/main.py        FastAPI endpoints (+ serves frontend)
  app/database.py    SQLite history
  ml/features.py     RDKit featurisation
  ml/train.py        model training & evaluation
  tests/             pytest suite
frontend/            index.html, app.js, style.css
```

## Run locally
```bash
cd backend
pip install -r requirements.txt
python -m ml.train          # trains model, writes ml/models/
uvicorn app.main:app --reload
```
Open http://localhost:8000 — API docs at http://localhost:8000/docs

## Deploy online (free)
**Live demo (in-browser version):** https://claude.ai/artifact/FVWjXVm2L1QgfzakRRbAp4

**Full Python version on Render:**
1. Sign in at https://render.com with GitHub.
2. New → Blueprint → choose this repo. Render reads `render.yaml` and builds the Dockerfile.
3. After ~5 min you get a URL like `https://saferx.onrender.com`.

(The free tier sleeps after inactivity; first load takes ~30 s.)

**With Docker:** `docker compose up --build`

**Tests:** `cd backend && pytest -q`

## Training on a large dataset
The built-in set has only ~70 positive pairs, so its ML scores are a demo (ROC-AUC ≈ 0.6).
For the real experiment, train on the TDC DrugBank DDI dataset (~190k pairs):
```bash
pip install PyTDC
python -m ml.train --tdc
```
Report ROC-AUC / F1 in your thesis and compare with published baselines.

## API
| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/drugs` | List drugs |
| GET | `/api/drugs/{name}` | Drug profile |
| GET | `/api/interaction?a=&b=` | Check one pair |
| POST | `/api/check` | Check full prescription + patient |
| GET | `/api/network` | Graph data |
| GET | `/api/history` | Saved checks |
| GET | `/api/model/metrics` | ML metrics |

Example:
```bash
curl -X POST localhost:8000/api/check -H 'Content-Type: application/json' \
  -d '{"drugs":["clopidogrel","omeprazole"],"patient":{"age":70,"egfr":40}}'
```

## Future work
- Graph Neural Network (PyTorch Geometric) on the drug interaction graph
- LLM-generated patient-friendly explanations / regional languages
- OCR of handwritten prescriptions
- Expand database using DrugBank / SIDER / TWOSIDES

## Data sources
DrugBank, PubChem (SMILES), Flockhart CYP450 table, BNF/Lexicomp-style textbook interactions, Therapeutics Data Commons.
