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


FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
