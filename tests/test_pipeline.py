# tests/test_pipeline.py
import pytest
from app.pipeline import predict_proba_from_dict
from app.model import load_metadata

NAMES = set(load_metadata().get("target_names", []))

def test_pipeline_predict_basic():
    label, proba, version = predict_proba_from_dict(
        {"sepal_length": 5.9, "sepal_width": 3.0, "petal_length": 5.1, "petal_width": 1.8}
    )
    assert label in NAMES
    assert set(proba.keys()) == NAMES
    s = sum(proba.values())
    assert 0.999 <= s <= 1.001
    assert isinstance(version, str) and len(version) > 0

def test_pipeline_missing_key_raises():
    with pytest.raises(KeyError):
        predict_proba_from_dict({"sepal_length": 5.1})  # faltan claves
