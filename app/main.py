from fastapi import FastAPI, HTTPException
from app.schemas import IrisFeatures, PredictionResponse
from app.pipeline import predict_proba_from_dict
from app.model import load_metadata
from fastapi.responses import RedirectResponse

app = FastAPI(
    title="Iris ML API",
    version="1.0.0",
    description="Servicio de predicción (árbol de decisión) para Iris"
)

@app.get("/")
def root():
    return RedirectResponse(url="/docs")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/metadata")
def metadata():
    return load_metadata()

@app.post("/predict", response_model=PredictionResponse)
def predict(body: IrisFeatures):
    try:
        label, proba, version = predict_proba_from_dict(body.model_dump())
        return {"species": label, "proba": proba, "model_version": version}
    except KeyError as e:
        raise HTTPException(status_code=422, detail=str(e))
