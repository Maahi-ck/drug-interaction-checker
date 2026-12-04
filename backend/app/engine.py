"""Interaction engine: 3 layers of evidence.

1. Curated known interactions (highest confidence)
2. Mechanistic inference from CYP450 enzyme profiles (inhibitor/inducer + substrate)
3. Machine-learning prediction from molecular structure (for unknown pairs)
Plus patient-specific checks (renal function, pregnancy, allergy, age).
"""
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from .knowledge import DRUGS, INTERACTIONS, SEVERITY_RANK

MODEL_PATH = Path(__file__).resolve().parent.parent / "ml" / "models" / "ddi_rf.joblib"
_KNOWN = {frozenset((a, b)): dict(severity=s, mechanism=m, effect=e, management=g)
          for a, b, s, m, e, g in INTERACTIONS}


def normalize(name: str) -> str:
    return name.strip().lower()


@lru_cache(maxsize=1)
def _model():
    if not MODEL_PATH.exists():
        return None
    import joblib
    return joblib.load(MODEL_PATH)


def ml_probability(a: str, b: str):
    model = _model()
    if model is None:
        return None
    from ml.features import pair_vector
    return float(model.predict_proba([pair_vector(DRUGS[a]["smiles"], DRUGS[b]["smiles"])])[0, 1])


def cyp_inference(a: str, b: str):
    """Infer interaction from enzyme profiles in both directions."""
    findings = []
    for x, y in ((a, b), (b, a)):
        dx, dy = DRUGS[x], DRUGS[y]
        for enz in set(dx["inhibits"]) & set(dy["substrate"]):
            findings.append(f"{x} inhibits {enz}, which metabolises {y} -> raised {y} levels")
        for enz in set(dx["induces"]) & set(dy["substrate"]):
            findings.append(f"{x} induces {enz}, which metabolises {y} -> reduced {y} effect")
    return findings


def check_pair(a: str, b: str) -> dict:
    a, b = normalize(a), normalize(b)
    for d in (a, b):
        if d not in DRUGS:
            raise KeyError(d)
    result = {"drug_a": a, "drug_b": b, "source": None, "severity": "none",
              "mechanism": None, "effect": None, "management": None,
              "cyp_findings": cyp_inference(a, b), "ml_probability": ml_probability(a, b)}
    known = _KNOWN.get(frozenset((a, b)))
    if known:
        result.update(known, source="curated database")
    elif result["cyp_findings"]:
        result.update(source="CYP450 mechanistic inference", severity="moderate",
                      mechanism="; ".join(result["cyp_findings"]),
                      effect="Altered drug exposure", management="Monitor clinically; consider dose adjustment")
    elif result["ml_probability"] is not None and result["ml_probability"] >= 0.6:
        result.update(source="ML prediction (structure-based)", severity="minor",
                      mechanism="Structural similarity to known interacting pairs",
                      effect="Possible interaction (unverified)", management="Review literature before co-prescribing")
    if result["severity"] != "none":
        result["alternatives"] = _alternatives(a, b)
    return result


def _alternatives(a: str, b: str):
    """Suggest substitutes for either drug that do not interact with the other."""
    out = []
    for keep, swap in ((a, b), (b, a)):
        for alt in DRUGS[swap]["alternatives"]:
            if alt in DRUGS and frozenset((keep, alt)) not in _KNOWN and not cyp_inference(keep, alt):
                out.append({"replace": swap, "with": alt})
    return out


def patient_checks(drugs, patient) -> list:
    alerts = []
    if not patient:
        return alerts
    egfr = patient.get("egfr")
    for d in drugs:
        info = DRUGS[d]
        if egfr is not None and egfr < 30 and info["renal"]:
            alerts.append({"drug": d, "type": "renal", "level": "major",
                           "message": f"{d} is renally cleared; eGFR {egfr} < 30 -> reduce dose or avoid"})
        elif egfr is not None and egfr < 60 and info["renal"]:
            alerts.append({"drug": d, "type": "renal", "level": "moderate",
                           "message": f"{d} is renally cleared; eGFR {egfr} -> consider dose adjustment"})
        if patient.get("pregnant") and info["preg"] in ("D", "X"):
            alerts.append({"drug": d, "type": "pregnancy", "level": "major",
                           "message": f"{d} is pregnancy category {info['preg']} -> avoid"})
        if (patient.get("age") or 0) >= 65 and info["cls"] in ("NSAID", "Opioid analgesic"):
            alerts.append({"drug": d, "type": "elderly", "level": "moderate",
                           "message": f"{d} ({info['cls']}) is a Beers-criteria caution in patients >= 65"})
        for allergy in patient.get("allergies", []):
            al = normalize(allergy)
            if al == d or al in info["cls"].lower():
                alerts.append({"drug": d, "type": "allergy", "level": "major",
                               "message": f"Patient allergy to '{allergy}' matches {d} ({info['cls']})"})
    return alerts


def check_prescription(drugs, patient=None) -> dict:
    drugs = list(dict.fromkeys(normalize(d) for d in drugs))
    unknown = [d for d in drugs if d not in DRUGS]
    valid = [d for d in drugs if d in DRUGS]
    pairs = [check_pair(a, b) for a, b in combinations(valid, 2)]
    hits = [p for p in pairs if p["severity"] != "none"]
    hits.sort(key=lambda p: -SEVERITY_RANK[p["severity"]])
    alerts = patient_checks(valid, patient)
    levels = [SEVERITY_RANK[p["severity"]] for p in hits] + [SEVERITY_RANK[a["level"]] for a in alerts]
    worst = max(levels, default=0)
    risk = {0: "safe", 1: "low", 2: "moderate", 3: "high"}[worst]
    return {"drugs": valid, "unknown_drugs": unknown, "risk_level": risk,
            "interactions": hits, "patient_alerts": alerts}


def network():
    nodes = [{"id": d, "cls": v["cls"]} for d, v in DRUGS.items()]
    links = [{"source": a, "target": b, "severity": s} for a, b, s, *_ in INTERACTIONS]
    return {"nodes": nodes, "links": links}
