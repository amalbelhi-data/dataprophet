from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(
        extra="forbid",      #Interdit tout champ qui n'est pas listé.         
        str_strip_whitespace=True,   #Supprime les espaces au début et à la fin des chaînes.
        json_schema_extra={  #Fournit l'exemple prérempli affiché dans /docs. Il ne sert qu'à la documentation et ne valide rien.
            "example": {
                "genre_bota": "Tilia",
                "espece": "henryana",
                "stadededeveloppement": "Arbre jeune",
                "hauteurarbre": "Moins de 10 m",
                "typenature": "Libre",
                "latitude": 45.167347,
                "longitude": 5.740972,
            }
        },
    )

    # Obligatoires (Field(...)) mais null accepté (| None) : les imputers s'en chargent.
    genre_bota: str | None = Field(..., min_length=1)
    espece: str | None = Field(..., min_length=1)
    stadededeveloppement: str | None = Field(..., min_length=1)
    hauteurarbre: str | None = Field(..., min_length=1)
    typenature: str | None = Field(..., min_length=1)
    latitude: float | None = Field(..., ge=-90, le=90, allow_inf_nan=False)
    longitude: float | None = Field(..., ge=-180, le=180, allow_inf_nan=False)


class PredictionResponse(BaseModel):
    prediction: float = Field(..., description="Année de plantation prédite (valeur brute)")
    label: str = Field(..., description="Texte lisible avec l'année arrondie")