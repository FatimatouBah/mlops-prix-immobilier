"""API REST d'estimation du prix d'un logement (Essonne, donnees DVF)."""
import json
import os
import time
from datetime import datetime, timezone
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")
METRICS_PATH = os.getenv("METRICS_PATH", "reports/metrics.json")
LOG_PATH = os.getenv("PREDICTION_LOG", "data/predictions_log.jsonl")
FEATURES = ["surface_reelle_bati", "nombre_pieces_principales", "surface_terrain", "est_maison", "longitude", "latitude"]

app = FastAPI(
    title="API d'estimation immobiliere",
    description="Estime le prix de vente d'un appartement ou d'une maison en Essonne a partir de ses caracteristiques.",
    version="1.0.0",
)


class Logement(BaseModel):
    type_bien: Literal["appartement", "maison"] = Field(description="Type de bien")
    surface: float = Field(ge=9, le=400, description="Surface habitable en m2")
    pieces: int = Field(ge=1, le=10, description="Nombre de pieces principales")
    surface_terrain: float = Field(default=0, ge=0, le=20000, description="Surface du terrain en m2 (0 pour un appartement)")
    longitude: float = Field(ge=1.8, le=2.7, description="Longitude (Essonne)")
    latitude: float = Field(ge=48.3, le=48.8, description="Latitude (Essonne)")

    model_config = {"json_schema_extra": {"example": {
        "type_bien": "appartement", "surface": 62, "pieces": 3, "surface_terrain": 0, "longitude": 2.37, "latitude": 48.69}}}


class Estimation(BaseModel):
    prix_estime: int = Field(description="Prix estime en euros")
    prix_m2: int = Field(description="Prix estime au m2 en euros")
    version_modele: str


def charger():
    if not os.path.exists(MODEL_PATH):
        return None, "aucun"
    modele = joblib.load(MODEL_PATH)
    version = datetime.fromtimestamp(os.path.getmtime(MODEL_PATH), timezone.utc).strftime("%Y%m%d-%H%M%S")
    return modele, version


modele, version_modele = charger()


def enregistrer(entree: dict, prix: float, duree_ms: float):
    """Garde une trace de chaque prediction : elle sert au suivi de la derive."""
    os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
    ligne = {"ts": datetime.now(timezone.utc).isoformat(), **entree, "prediction": prix, "latence_ms": round(duree_ms, 2), "version_modele": version_modele}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(ligne) + "\n")


@app.get("/health", summary="Etat du service")
def health():
    return {"status": "ok" if modele is not None else "modele_absent", "version_modele": version_modele}


@app.get("/model-info", summary="Informations sur le modele en service")
def model_info():
    infos = {"version_modele": version_modele, "features": FEATURES}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, encoding="utf-8") as f:
            m = json.load(f)
        infos["algorithme"] = m.get("algorithme")
        infos["performance_test"] = m.get("test_reference_2022_2023")
    return infos


@app.post("/predict", response_model=Estimation, summary="Estimer le prix d'un logement")
def predict(logement: Logement):
    if modele is None:
        raise HTTPException(status_code=503, detail="Modele non charge")
    debut = time.perf_counter()
    ligne = {
        "surface_reelle_bati": logement.surface,
        "nombre_pieces_principales": logement.pieces,
        "surface_terrain": logement.surface_terrain,
        "est_maison": int(logement.type_bien == "maison"),
        "longitude": logement.longitude,
        "latitude": logement.latitude,
    }
    prix = float(modele.predict(pd.DataFrame([ligne], columns=FEATURES))[0])
    enregistrer(ligne, round(prix), (time.perf_counter() - debut) * 1000)
    return Estimation(prix_estime=round(prix), prix_m2=round(prix / logement.surface), version_modele=version_modele)
