"""Barriere de qualite : un modele moins bon que ces seuils ne doit pas etre deploye."""
import json, os

SEUIL_MAPE = 0.25
SEUIL_R2 = 0.60


def test_performance_du_modele_en_service():
    chemin = os.path.join(os.path.dirname(__file__), "..", "reports", "metrics.json")
    with open(chemin, encoding="utf-8") as f:
        m = json.load(f)["test_reference_2022_2023"]
    assert m["mape"] <= SEUIL_MAPE
    assert m["r2"] >= SEUIL_R2
