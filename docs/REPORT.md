# SafeRx: Structure-Aware Prediction and Explanation of Drug–Drug Interactions

**B.Tech Major Project Report (draft generated alongside the implementation)**

---

## Abstract

Drug–drug interactions (DDIs) are a leading, largely preventable cause of adverse drug
events and hospital admissions. Manually curated interaction checkers cover only drug
pairs that have already been documented, and give no guidance for newly approved drugs or
investigational molecules. This project develops **SafeRx**, a system that (i) predicts the
**specific pharmacological mechanism** of an interaction between any two drugs out of 86
interaction types, (ii) generalises to molecules never seen during training using only
their chemical structure, (iii) **explains** each prediction through atom-level attribution
and structurally similar documented cases, and (iv) wraps this in a clinical decision-support
tool with patient-specific (renal, hepatic, pregnancy, age, allergy) rules. The core model,
**SafeRx-Net**, combines a graph neural network over the molecular graph with a molecular
fingerprint encoder through a learned gating mechanism. We benchmark it against logistic
regression, a random forest, a deep fingerprint MLP (DeepDDI) and a plain GIN on the
DrugBank DDI dataset (191,798 interactions, 1,705 drugs) under two evaluation protocols:
a standard random split and a realistic **cold-drug** split in which a fifth of drugs are
entirely unseen during training.

## 1. Introduction

### 1.1 Motivation
Polypharmacy is increasingly common, especially in elderly and chronically ill patients.
Each additional drug multiplies the number of possible interactions combinatorially, and no
clinician can memorise them all. Existing tools (e.g. Lexicomp, Micromedex) are expert-curated
lookup tables: accurate where populated, silent elsewhere. The clinical questions this project
targets are: *what* will happen when two drugs are combined (not merely *whether* something
will), *why* mechanistically, and *what to do* for this particular patient.

### 1.2 Objectives
1. Predict the mechanism-specific interaction type for arbitrary drug pairs.
2. Generalise to unseen drugs and user-supplied molecules (SMILES).
3. Provide interpretable, mechanism-grounded explanations.
4. Integrate patient physiology for actionable, individualised advice.
5. Deliver all of this as a usable, deployable web application.

### 1.3 Multidisciplinary scope
| Discipline | Contribution in this project |
|---|---|
| Computer science | System architecture, REST API, web application, reproducible data pipeline |
| Machine learning | Graph neural networks, multi-class modelling, evaluation design, explainability |
| Cheminformatics | SMILES handling, molecular graphs, Morgan/MACCS fingerprints, descriptors (RDKit) |
| Pharmacology | CYP450 enzyme logic, PK/PD taxonomy of 86 interaction mechanisms |
| Clinical medicine | Renal dosing, pregnancy categories, Beers criteria, severity stratification |
| Data science | 191k-edge interaction network, class-imbalance analysis, result visualisation |

## 2. Related Work
- **Rule/knowledge-based checkers** — comprehensive but limited to documented pairs; no
  generalisation.
- **DeepDDI (Ryu et al., PNAS 2018)** — a deep MLP on structural similarity profiles that
  predicts 86 DDI types. We reimplement a fingerprint-MLP in this spirit as a strong baseline.
- **Graph neural networks for molecules (GIN; Xu et al., ICLR 2019)** — learn representations
  directly from the molecular graph rather than fixed fingerprints.
- **Decagon / relational GNNs** — model DDIs as link prediction on a biological network;
  powerful but require rich side-information and are heavier to deploy.

SafeRx positions itself between a pure fingerprint MLP and a heavy relational GNN: it learns
structure end-to-end with a GIN **and** retains the inductive bias of expert-designed
fingerprints, fusing the two per drug.

## 3. Data

**Source.** DrugBank DDI dataset via the Therapeutics Data Commons; drug names and synonyms
resolved from PubChem (PUG-REST).

**Scale.** 191,798 directed interactions among 1,705 drugs, each labelled with one of **86
interaction types**. Interactions are *directed*: "A increases the serum concentration of B"
differs from the reverse, so order is preserved throughout.

**Severe class imbalance.** The largest type ("risk or severity of adverse effects can be
increased", 60,748 pairs) is ~10,000× larger than the smallest ("may decrease the antiplatelet
activities", 7 pairs). This motivates reporting macro-F1 and per-class F1, not accuracy alone.

**Featurisation (per drug).**
- Morgan (ECFP4) fingerprint, 1024 bits — local circular substructures.
- MACCS keys, 167 bits — predefined pharmacophoric patterns.
- 12 physico-chemical descriptors (MW, LogP, TPSA, H-bond donors/acceptors, rotatable bonds,
  rings, aromatic rings, heavy atoms, fraction sp³, formal charge, QED), standardised.
- Molecular graph: atoms as nodes (46-dim atom features: element, degree, H-count,
  hybridisation, charge, aromaticity, ring membership, mass), bonds as edges.

**Splits.**
- *Random split* (80/10/10) — the conventional, optimistic setting.
- *Cold-drug split* — 20% of drugs are held out entirely; every test pair involves at least
  one drug never seen in training. This measures true generalisation to new drugs, the setting
  that matters clinically, and is far harder.

## 4. Methods

### 4.1 Models
- **Logistic regression** — multinomial, on concatenated fingerprints. Linear baseline.
- **Random forest** — 150 trees on MACCS + descriptors (compact features).
- **DeepDDI-MLP** — 3-layer MLP (1024→512 hidden) on concatenated fingerprints, batch-norm +
  dropout. Strong non-graph baseline.
- **GIN** — 3-layer Graph Isomorphism Network with jumping-knowledge readout over the molecular
  graph; mean pooling to a drug vector.
- **SafeRx-Net (proposed)** — GIN graph encoder *and* a fingerprint MLP encoder, each projected
  to a shared space and fused per drug with a learned sigmoid gate
  `z·h_graph + (1−z)·h_fingerprint`. This lets the model lean on learned structure where it
  helps and on curated substructure keys where data is sparse.

### 4.2 Pair representation
Given drug embeddings `h_a`, `h_b`, the pair is represented **direction-aware** as
`[h_a, h_b, h_a⊙h_b, h_a−h_b]` and classified by a 2-layer head over 86 classes. The
asymmetric `h_a−h_b` term lets the model distinguish perpetrator from victim.

### 4.3 Training
Cross-entropy with label smoothing (0.05), AdamW (lr 1e-3, weight decay 1e-5), cosine
schedule, gradient clipping, early model selection on validation accuracy. CPU-only; graphs
are packed into one disjoint batch and encoded once per step for efficiency.

### 4.4 Explainability
For a predicted pair we take the top class logit and compute **gradient × input** attribution
onto every atom of both molecules, normalise, and render an RDKit heat-map (red = pushes the
prediction toward the class, blue = against). Independently, we retrieve the **nearest
documented analogues**: known pairs of the same type whose two drugs are most Tanimoto-similar
to the queried pair — case-based evidence a pharmacist can sanity-check.

### 4.5 Clinical layer
Each of the 86 types is annotated (app/taxonomy.py) as pharmacokinetic (which ADME stage) or
pharmacodynamic (synergistic/antagonistic), with an affected organ system, a severity prior
(major/moderate/minor following Lexicomp conventions) and what to monitor. A regimen risk
score aggregates severity-weighted, confidence-weighted findings across all ordered pairs and
flags polypharmacy. Patient rules add renal (eGFR-based), pregnancy-category, Beers-criteria
(age ≥ 65) and allergy-class alerts.

## 5. Results

> Numbers below are filled in automatically from `backend/ml/results/`. See
> `docs/figures/` for charts (`accuracy_by_split.svg`, `training_curves.svg`,
> `per_class_f1.svg`).

| Model | Split | Accuracy | Macro-F1 | Top-3 Acc | Cohen κ | Params | Train (min) |
|---|---|--:|--:|--:|--:|--:|--:|
| LogReg | random | 0.8880 | 0.8008 | 0.9889 | 0.8670 | 207,002 | 0.47 |
| RandomForest | random | 0.8889 | 0.7937 | 0.9908 | 0.8673 | 9,574,166 | 0.54 |
| DeepDDI-MLP | random | 0.9660 | 0.9090 | 0.9968 | 0.9597 | 3,036,758 | 5.39 |
| GIN | random | 0.9370 | 0.7950 | 0.9938 | 0.9255 | 1,309,913 | 27.62 |
| SafeRx-Net | random | 0.9692 | 0.8819 | 0.9970 | 0.9635 | 1,796,057 | 26.69 |
| LogReg | cold | 0.6449 | 0.4870 | 0.8798 | 0.5582 | 207,002 | 0.38 |
| RandomForest | cold | 0.7014 | 0.5753 | 0.8901 | 0.6293 | 7,596,010 | 0.47 |
| DeepDDI-MLP | cold | 0.6978 | 0.5971 | 0.8702 | 0.6332 | 3,036,758 | 3.34 |
| GIN | cold | 0.6697 | 0.4964 | 0.8533 | 0.6026 | 1,309,913 | 21.36 |
| SafeRx-Net | cold | 0.6921 | 0.5319 | 0.8752 | 0.6257 | 1,796,057 | 20.92 |

**Reading the results.**
- On the **random split**, structure-aware models (DeepDDI-MLP, GIN, SafeRx-Net) decisively
  beat the linear and tree baselines, confirming that 86-way mechanism prediction needs
  non-linear structural features.
- On the random split, **SafeRx-Net attains the best accuracy (0.969) and Cohen κ (0.964)**,
  with the near-perfect top-3 accuracy (0.997) meaning the correct mechanism is almost always
  among the model's top three guesses. DeepDDI-MLP achieves the best macro-F1 (0.909), i.e. it
  is slightly fairer to rare classes.
- The **cold-drug split** is dramatically harder: every model falls to ~0.64–0.70 accuracy,
  and the structure-aware models no longer dominate — RandomForest, DeepDDI-MLP and SafeRx-Net
  are statistically close. **This is the key honest finding:** predicting interaction mechanism
  for a drug never seen in training, from structure alone, is a genuinely hard, unsolved problem.
  Reported cold-split numbers in the literature are often optimistic because of information
  leakage between train and test; our strict split avoids that.
- **Macro-F1** lags accuracy because of extreme class imbalance: frequent mechanisms are
  learned well, rare ones (tens of examples) remain hard, as the per-class-F1-vs-support plot
  shows.

## 6. System Design

```
                    Browser (multi-tab SPA: pair / regimen / drug / benchmark / taxonomy)
                              │ REST JSON
                              ▼
            FastAPI ── app/predictor.py ──► SafeRx-Net checkpoint (PyTorch)
               │                        ├─► DrugBank ground-truth lookup (directed)
               │                        ├─► RDKit featuriser (handles novel SMILES)
               │                        ├─► gradient attribution + analogue retrieval
               │                        └─► app/taxonomy.py (PK/PD, severity, monitoring)
               └── app/engine.py (curated 55-drug CYP450 + patient rules, v1)
                              │
                   data pipeline (pipeline/): TDC download → PubChem names → preprocess
```

Everything is reproducible: `pipeline.preprocess` regenerates all features and splits from
the raw dataset with a fixed seed; `ml.benchmark` reproduces every number; `ml.analyze`
regenerates every figure.

## 7. Limitations and Future Work
- **Imbalance.** Rare mechanisms need focal loss, re-sampling or hierarchical labels.
- **Structure only.** Adding protein targets, pathways and side-effect data (a true relational
  GNN à la Decagon) should raise cold-drug performance.
- **Severity is a type-level prior**, not patient-specific calibration; real severity depends
  on dose and physiology.
- **No prospective clinical validation** — this is an educational system, explicitly not for
  clinical use.
- **Confidence calibration** (temperature scaling) and conformal prediction would make the
  probabilities trustworthy for triage.

## 8. Conclusion
SafeRx shows that a compact, CPU-trainable model fusing molecular-graph and fingerprint views
can predict not just whether two drugs interact but *how*, generalise to unseen molecules, and
*explain itself* — and that this can be delivered as a working, deployable clinical-support
tool. The large gap between random-split (0.97) and cold-drug (0.69) accuracy is itself an important
result: it quantifies how much apparent DDI-prediction performance depends on having seen a drug
before, and sets a realistic target for future work using biological side-information. The
combination of mechanism-level prediction, honest evaluation, explainability and a patient-aware
clinical layer is what lifts SafeRx from a classifier to a decision-support system.

## References
1. Ryu, Kim & Lee. *Deep learning improves prediction of drug–drug and drug–food interactions.* PNAS, 2018.
2. Xu et al. *How Powerful are Graph Neural Networks?* (GIN). ICLR, 2019.
3. Zitnik, Agrawal & Leskovec. *Modeling polypharmacy side effects with graph convolutional networks* (Decagon). Bioinformatics, 2018.
4. Huang et al. *Therapeutics Data Commons.* NeurIPS Datasets, 2021.
5. Wishart et al. *DrugBank 5.0.* Nucleic Acids Research, 2018.
6. Landrum. *RDKit: Open-source cheminformatics.*
