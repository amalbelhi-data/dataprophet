from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from schemas import CustomerFeatures, PredictionResponse

MODEL_PATH = Path(__file__).parent / "model.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Démarrage : chargement unique du modèle
    app.state.model = joblib.load(MODEL_PATH)
    print(f"Modèle chargé : {type(app.state.model).__name__}")
    yield
    # Arrêt
    app.state.model = None


app = FastAPI(
    title="DataProphet API",
    description="API de prédiction servant un modèle scikit-learn.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok", "message": "Le service est actif"}


@app.post("/api/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures):
    model = app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    # None -> NaN pour que les imputers du pipeline fonctionnent
    row = {k: (np.nan if v is None else v) for k, v in features.model_dump().items()}

    # DataFrame 2D d'une ligne : forme (1, 7), colonnes nommées
    X = pd.DataFrame([row])

    # Même ordre de colonnes qu'à l'entraînement
    if hasattr(model, "feature_names_in_"):
        X = X[list(model.feature_names_in_)]

    prediction = float(model.predict(X)[0])
    return PredictionResponse(
        prediction=prediction,
        label=f"Année de plantation estimée : {round(prediction)}",
    )