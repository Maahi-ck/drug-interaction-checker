import os
import tempfile

os.environ["DDI_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")

from fastapi.testclient import TestClient  # noqa: E402

from app import engine  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)


def test_known_major_interaction():
    r = engine.check_pair("Warfarin", "aspirin")
    assert r["severity"] == "major" and r["source"] == "curated database"


def test_order_invariant():
    assert engine.check_pair("aspirin", "warfarin")["severity"] == "major"


def test_clopidogrel_omeprazole_suggests_pantoprazole():
    r = engine.check_pair("clopidogrel", "omeprazole")
    assert {"replace": "omeprazole", "with": "pantoprazole"} in r["alternatives"]


def test_cyp_inference_for_uncurated_pair():
    r = engine.check_pair("ketoconazole", "amlodipine")
    assert r["source"] == "CYP450 mechanistic inference"
    assert any("CYP3A4" in f for f in r["cyp_findings"])


def test_safe_pair():
    assert engine.check_pair("paracetamol", "amoxicillin")["severity"] == "none"


def test_patient_alerts():
    res = engine.check_prescription(["metformin", "warfarin"], {"egfr": 25, "pregnant": True, "allergies": []})
    types = {a["type"] for a in res["patient_alerts"]}
    assert {"renal", "pregnancy"} <= types and res["risk_level"] == "high"


def test_allergy_by_class():
    res = engine.check_prescription(["amoxicillin"], {"allergies": ["penicillin"]})
    assert res["patient_alerts"][0]["type"] == "allergy"


def test_api_check_and_history():
    r = client.post("/api/check", json={"drugs": ["simvastatin", "clarithromycin", "foo"],
                                        "patient_name": "Test", "save": True})
    body = r.json()
    assert r.status_code == 200 and body["risk_level"] == "high" and body["unknown_drugs"] == ["foo"]
    assert client.get("/api/history").json()[0]["id"] == body["record_id"]


def test_api_unknown_drug_404():
    assert client.get("/api/interaction", params={"a": "x", "b": "aspirin"}).status_code == 404


def test_network():
    n = client.get("/api/network").json()
    assert len(n["nodes"]) > 40 and len(n["links"]) > 50
