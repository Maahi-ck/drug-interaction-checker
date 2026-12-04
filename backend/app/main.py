"""FastAPI application: REST API + serves the web frontend."""
import json
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import database, engine
from .knowledge import DRUGS

app = FastAPI(title="Drug-Drug Interaction Checker", version="1.0.0",
              description="Educational DDI checker - not a substitute for professional medical advice.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
database.init_db()


class Patient(BaseModel):
    age: Optional[int] = Field(None, ge=0, le=120)
    egfr: Optional[float] = Field(None, ge=0, description="Kidney function, mL/min/1.73m2")
    pregnant: bool = False
    allergies: List[str] = []


class PrescriptionRequest(BaseModel):
    drugs: List[str] = Field(..., min_length=1)
    patient: Optional[Patient] = None
    patient_name: Optional[str] = None
    save: bool = False


@app.get("/api/health")
def health():
    return {"status": "ok", "drugs": len(DRUGS), "ml_model_loaded": engine._model() is not None}


@app.get("/api/drugs")
def list_drugs():
    return [{"name": d, "class": v["cls"], "pregnancy_category": v["preg"]} for d, v in sorted(DRUGS.items())]


@app.get("/api/drugs/{name}")
def get_drug(name: str):
    d = DRUGS.get(engine.normalize(name))
    if not d:
        raise HTTPException(404, f"Unknown drug: {name}")
    return {"name": engine.normalize(name), **d}


@app.get("/api/interaction")
def interaction(a: str, b: str):
    try:
        return engine.check_pair(a, b)
    except KeyError as e:
        raise HTTPException(404, f"Unknown drug: {e.args[0]}")


@app.post("/api/check")
def check(req: PrescriptionRequest):
    patient = req.patient.model_dump() if req.patient else None
    result = engine.check_prescription(req.drugs, patient)
    if req.save:
        result["record_id"] = database.save_check(req.patient_name, result["drugs"], patient, result)
    return result


@app.get("/api/history")
def history():
    return database.list_checks()


@app.get("/api/network")
def network():
    return engine.network()


@app.get("/api/model/metrics")
def metrics():
    p = engine.MODEL_PATH.parent / "metrics.json"
    if not p.exists():
        raise HTTPException(404, "Model not trained. Run: python -m ml.train")
    return json.loads(p.read_text())


# ===================== v2: full DrugBank model =====================
from typing import Union  # noqa: E402

from .predictor import get_predictor  # noqa: E402
from .taxonomy import T as TAXONOMY, describe  # noqa: E402

DrugRef = Union[str, dict]  # name / synonym / DrugBank ID, or {"smiles": ..., "name": ...}


class PairRequest(BaseModel):
    a: DrugRef
    b: DrugRef
    explain: bool = True
    top_k: int = Field(3, ge=1, le=10)


class RegimenRequest(BaseModel):
    drugs: List[DrugRef] = Field(..., min_length=2, max_length=15)
    patient: Optional[Patient] = None


def _ref(p, x):
    if isinstance(x, dict):
        if "smiles" not in x:
            raise HTTPException(422, "Custom molecule needs a 'smiles' field")
        try:
            p.featurise_smiles(x["smiles"])
        except ValueError:
            raise HTTPException(422, f"Invalid SMILES: {x['smiles']}")
        return x
    i = p.resolve(x)
    if i is None:
        sugg = [s["name"] for s in p.search(x, 3)]
        raise HTTPException(404, f"Unknown drug '{x}'." + (f" Did you mean: {', '.join(sugg)}?" if sugg else ""))
    return i


@app.get("/api/v2/search")
def v2_search(q: str, limit: int = 10):
    return get_predictor().search(q, limit)


@app.get("/api/v2/drug/{query}")
def v2_drug(query: str):
    p = get_predictor()
    i = p.resolve(query)
    if i is None:
        raise HTTPException(404, f"Unknown drug: {query}")
    return p.profile(i)


@app.post("/api/v2/pair")
def v2_pair(req: PairRequest):
    p = get_predictor()
    return p.predict_pair(_ref(p, req.a), _ref(p, req.b), k=req.top_k, explain=req.explain)


@app.post("/api/v2/regimen")
def v2_regimen(req: RegimenRequest):
    p = get_predictor()
    refs = [_ref(p, x) for x in req.drugs]
    res = p.regimen(refs)
    names = [x if isinstance(x, str) else "" for x in req.drugs]
    curated = [n.lower() for n in names if n and n.lower() in DRUGS]
    res["patient_alerts"] = engine.patient_checks(curated, req.patient.model_dump()) if req.patient else []
    res["clinical_rules"] = engine.check_prescription(curated)["interactions"] if len(curated) > 1 else []
    return res


@app.get("/api/v2/benchmark")
def v2_benchmark():
    res = Path(__file__).resolve().parents[1] / "ml" / "results"
    out = [json.loads(f.read_text()) for f in sorted(res.glob("*_*.json"))]
    for r in out:
        r.pop("per_class_f1", None)
    return out


@app.get("/api/v2/dataset")
def v2_dataset():
    p = get_predictor()
    counts = p.partners.type.value_counts()
    types = [{"type": t, "count": int(counts.get(t, 0)), "text": p.types[t], **describe(t)} for t in sorted(p.types)]
    return {"n_drugs": len(p.drugs), "n_interactions": len(p.partners), "n_types": len(types), "types": types,
            "model_loaded": p.model is not None, "taxonomy_size": len(TAXONOMY)}


FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
