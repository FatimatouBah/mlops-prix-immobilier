import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dates import bornes_mois, fenetre_avant


def test_fenetre_glissante():
    assert fenetre_avant("2024-03", 24) == ("2022-03-01", "2024-02-29")
    assert fenetre_avant("2024-01", 24) == ("2022-01-01", "2023-12-31")


def test_bornes_du_mois():
    assert bornes_mois("2025-02") == ("2025-02-01", "2025-02-28")
