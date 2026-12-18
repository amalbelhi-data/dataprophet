from fastapi import FastAPI

app = FastAPI(
    title="DataProphet API",
    description="API de prédiction servant un modèle scikit-learn.",
)

@app.get("/health")
def health():
    return {"status": "ok", "message": "Le service est actif"}