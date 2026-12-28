import os, subprocess, sys
import pandas as pd

RACINE = os.path.join(os.path.dirname(__file__), "..")


def test_nettoyage_respecte_les_bornes(tmp_path):
    brut = tmp_path / "brut"
    subprocess.run([sys.executable, os.path.join(RACINE, "tests", "make_synthetic.py"), str(brut)], check=True)
    sortie, rapport = tmp_path / "out", tmp_path / "rep"
    subprocess.run([sys.executable, os.path.join(RACINE, "src", "prepare.py"), str(brut), str(sortie), str(rapport)], check=True, capture_output=True)
    df = pd.read_csv(sortie / "dvf_clean.csv")
    assert len(df) > 1000
    assert df["valeur_fonciere"].between(20_000, 3_000_000).all()
    assert df["surface_reelle_bati"].between(9, 400).all()
    assert df["prix_m2"].between(800, 12_000).all()
    assert df["id_mutation"].is_unique
    assert set(df["type_local"]) <= {"Appartement", "Maison"}
    assert df[["surface_reelle_bati", "nombre_pieces_principales", "longitude", "latitude"]].notna().all().all()
