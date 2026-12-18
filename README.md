
# DataProphet — API de prédiction ML

## Présentation

Ce projet consiste à exposer un modèle de Machine Learning
via une API REST construite avec FastAPI.

Le modèle utilisé est un RandomForestRegressor entraîné
pour prédire l'année de plantation d'un arbre.

## Technologies

- Python 3.13
- FastAPI
- Uvicorn
- Pydantic
- Scikit-learn
- Joblib
- Pandas
- NumPy

## Structure du projet

```text
dataprophet/
├── main.py
├── schemas.py
├── model.joblib
├── environment.yml
├── example.json
├── README.md
└── .gitignore
```

## Installation

Créer l'environnement Conda :

```bash
conda env create -f environment.yml
```

Activer l'environnement :

```bash
conda activate dataprophet
```

## Lancement de l'API

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

## Documentation Swagger

Ouvrir :

http://127.0.0.1:8000/docs

## Vérification du service

Endpoint :

GET /health

Réponse :

```json
{
    "status": "ok"
}
```

## Prédiction

Endpoint :

POST /api/predict

Exemple de données :

```json
{
    "genre_bota": "Tilia",
    "espece": "henryana",
    "stadededeveloppement": "Arbre jeune",
    "hauteurarbre": "Moins de 10 m",
    "typenature": "Libre",
    "latitude": 45.167347,
    "longitude": 5.740972
}
```

Exemple de réponse :

```json
{
    "prediction": 1993.0122295037654,
    "label": "Année de plantation estimée : 1993"
}
```

## Technologies de prétraitement

Le pipeline Scikit-learn contient :

- Imputation des valeurs manquantes
- Standardisation des variables numériques
- One-Hot Encoding des variables catégorielles
- RandomForestRegressor

Le pipeline complet est chargé une seule fois
au démarrage de l'application.

## Sécurité

Ne charger que des fichiers joblib de confiance.
La désérialisation de fichiers non fiables peut exécuter du code.
