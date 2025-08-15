# tests/test_app.py
from fastapi.testclient import TestClient
from app.main import app
from app.model import load_metadata

client = TestClient(app)
NAMES = set(load_metadata().get("target_names", []))

def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_metadata_ok():
    r = client.get("/metadata")
    assert r.status_code == 200
    j = r.json()
    for k in ["model_name", "model_version", "sklearn_version", "feature_order", "target_names", "accuracy_test"]:
        assert k in j

def test_predict_ok():
    payload = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    j = r.json()
    assert set(j["proba"].keys()) == NAMES
    assert j["species"] in NAMES
    s = sum(j["proba"].values())
    assert 0.999 <= s <= 1.001  # tolerancia numérica

def test_predict_validation_422_missing_field():
    payload = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4}  # falta petal_width
    r = client.post("/predict", json=payload)
    assert r.status_code == 422

def test_predict_validation_422_negative():
    payload = {"sepal_length": -1.0, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
