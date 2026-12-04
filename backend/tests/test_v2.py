"""Tests for the full-dataset v2 stack (predictor, taxonomy, API).

These require the processed dataset (run pipeline.preprocess). The ML model is
optional: prediction tests are skipped if no checkpoint is present.
"""
import os
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / ".." / "data" / "processed"
pytestmark = pytest.mark.skipif(not (DATA / "drugs.csv").exists(),
                                reason="processed dataset not built (run python -m pipeline.preprocess)")


@pytest.fixture(scope="module")
def pred():
    from app.predictor import get_predictor
    return get_predictor()


def test_taxonomy_covers_all_types():
    from app.taxonomy import T
    assert set(T) == set(range(86))
    for v in T.values():
        assert v[0] in ("PK", "PD")
        assert v[3] in ("major", "moderate", "minor")


def test_search_and_resolve(pred):
    assert pred.resolve("warfarin") is not None
    assert pred.resolve("DB00682") == pred.resolve("warfarin")  # id and name agree
    hits = pred.search("atorva")
    assert any(h["name"] == "atorvastatin" for h in hits)
    assert pred.resolve("not-a-real-drug-xyz") is None


def test_documented_pair_matches_drugbank(pred):
    a, b = pred.resolve("warfarin"), pred.resolve("fluconazole")
    r = pred.predict_pair(a, b, explain=False)
    assert any(d["documented"] for d in r["directions"])


def test_directionality(pred):
    """Interactions are directed: the two directions are reported separately."""
    a, b = pred.resolve("warfarin"), pred.resolve("aspirin")
    r = pred.predict_pair(a, b, explain=False)
    assert len(r["directions"]) == 2
    assert r["directions"][0]["perpetrator"] != r["directions"][1]["perpetrator"]


def test_novel_molecule_by_smiles(pred):
    a = pred.resolve("warfarin")
    r = pred.predict_pair(a, {"smiles": "CC(=O)Nc1ccc(O)cc1", "name": "paracetamol-like"}, explain=False)
    assert r["drug_b"]["idx"] is None  # treated as novel
    if pred.model is not None:
        assert r["directions"][0]["predictions"][0]["probability"] > 0


def test_invalid_smiles_raises(pred):
    with pytest.raises(ValueError):
        pred.featurise_smiles("this is not a molecule (((")


@pytest.mark.skipif("not __import__('app.predictor', fromlist=['get_predictor']).get_predictor().model",
                    reason="no trained checkpoint")
def test_explanation_outputs_heatmaps(pred):
    a, b = pred.resolve("simvastatin"), pred.resolve("clarithromycin")
    r = pred.predict_pair(a, b, explain=True)
    ex = r["explanation"]
    assert ex["drug_a"]["heatmap_svg"].strip().startswith("<svg") or "<svg" in ex["drug_a"]["heatmap_svg"]
    assert len(ex["analogues"]) > 0


def test_regimen_scoring(pred):
    idx = [pred.resolve(d) for d in ["warfarin", "aspirin", "simvastatin"]]
    res = pred.regimen(idx)
    assert res["pairs_checked"] == 6  # 3 drugs, directed
    assert res["risk_level"] in ("high", "moderate", "low", "none")
    assert "system_burden" in res


def test_profile_has_descriptors(pred):
    p = pred.profile(pred.resolve("atorvastatin"))
    assert p["descriptors"]["mol_wt"] > 0
    assert "lipinski" in p
    assert p["structure_svg"].count("<svg") == 1


# ---- API layer ----
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def test_api_dataset(client):
    d = client.get("/api/v2/dataset").json()
    assert d["n_types"] == 86 and d["n_drugs"] > 1000


def test_api_pair_and_unknown(client):
    r = client.post("/api/v2/pair", json={"a": "warfarin", "b": "fluconazole", "explain": False})
    assert r.status_code == 200
    bad = client.post("/api/v2/pair", json={"a": "warfarin", "b": "zzzznotadrug", "explain": False})
    assert bad.status_code == 404
    assert "Unknown drug" in bad.json()["detail"]


def test_api_regimen(client):
    r = client.post("/api/v2/regimen", json={"drugs": ["warfarin", "aspirin"], "patient": {"egfr": 20}})
    assert r.status_code == 200 and "findings" in r.json()
