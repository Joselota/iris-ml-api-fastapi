# app/pipeline.py
from __future__ import annotations
import numpy as np
from .model import load_model, load_metadata

_model = None
_meta  = None

# Mapea tus claves de la API (Pydantic) a los nombres que tiene el modelo en feature_order
API2MODEL = {
    "sepal_length": "sepal length (cm)",
    "sepal_width":  "sepal width (cm)",
    "petal_length": "petal length (cm)",
    "petal_width":  "petal width (cm)",
}
MODEL2API = {v: k for k, v in API2MODEL.items()}

def get_model_and_meta():
    global _model, _meta
    if _model is None:
        _model = load_model()
        _meta  = load_metadata()
    return _model, _meta

def predict_proba_from_dict(features: dict[str, float]):
    model, meta = get_model_and_meta()
    order = meta.get("feature_order", [])

    # Construye el vector en el orden EXACTO que espera el modelo
    row = []
    missing = []
    for model_name in order:
        api_key = MODEL2API.get(model_name, model_name)  # admite ambos estilos
        if api_key not in features:
            missing.append(f"{api_key} (para '{model_name}')")
        else:
            row.append(features[api_key])

    if missing:
        raise KeyError("Faltan claves en el payload: " + ", ".join(missing))

    X = np.array([row], dtype=float)

    probs = model.predict_proba(X)[0]
    idx   = int(probs.argmax())

    names = meta.get("target_names", [])
    label = names[idx] if 0 <= idx < len(names) else str(idx)

    proba = {
        (names[i] if 0 <= i < len(names) else str(i)): float(round(probs[i], 4))
        for i in range(len(probs))
    }
    version = meta.get("model_version", "unknown")
    return label, proba, version
