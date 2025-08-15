# app/model.py
import os, json
from pathlib import Path
import joblib

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
META_PATH  = Path(os.getenv("META_PATH",  "models/metadata.json"))

def load_model():
    return joblib.load(MODEL_PATH)

def load_metadata() -> dict:
    if META_PATH.exists():
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    # fallback mínimo
    return {"model_version": "unknown", "feature_order": [], "target_names": []}
