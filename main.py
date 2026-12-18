
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, Request
from schemas import CustomerFeatures, PredictionResponse


FEATURE_COLUMNS = [
    "genre_bota",
    "espece",
    "stadededeveloppement",
    "hauteurarbre",
    "typenature",
    "latitude",
    "longitude"
]


@asynccontextmanager
async def lifespan(app: FastAPI):

    model_path = Path(__file__).with_name("model.joblib")

    app.state.model = joblib.load(model_path)

    yield

    app.state.model = None


app = FastAPI(
    title="DataProphet API",
    description="""
    API de prédiction de l'année de plantation des arbres.

    Cette API utilise un modèle RandomForestRegressor
    entraîné avec Scikit-learn.
    """,
    version="1.0.0",
    lifespan=lifespan
)


# Route de vérification
@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# Route de prédiction
@app.post(
    "/api/predict",
    response_model=PredictionResponse,
    summary="Prédire l'année de plantation"
)
def predict(
    features: CustomerFeatures,
    request: Request
):

    # Récupération du modèle chargé au démarrage
    model = request.app.state.model

    # Conversion des données Pydantic en dictionnaire
    data = features.model_dump()

    # Création d'un DataFrame avec les colonnes attendues
    input_data = pd.DataFrame(
        [data],
        columns=FEATURE_COLUMNS
    )

    # Conversion des valeurs null en NaN
    input_data = input_data.replace({None: np.nan})

    # Prédiction avec le pipeline Scikit-learn
    prediction = float(model.predict(input_data)[0])

    # Création du label lisible
    year = round(prediction)

    return PredictionResponse(
        prediction=prediction,
        label=f"Année de plantation estimée : {year}"
    )
