"""Nettoyage des donnees DVF (ventes immobilieres) : appartements et maisons.

Entree  : data/dvf_<annee>.csv.gz
Sortie  : data/processed/dvf_clean.csv et reports/preprocessing_report.json
"""
import glob
import json
import os
import sys

import pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/processed"
REPORT = sys.argv[3] if len(sys.argv) > 3 else "reports"

COLONNES = [
    "id_mutation", "date_mutation", "nature_mutation", "valeur_fonciere",
    "code_postal", "code_commune", "nom_commune", "id_parcelle",
    "type_local", "surface_reelle_bati", "nombre_pieces_principales",
    "surface_terrain", "longitude", "latitude",
]

# bornes de plausibilite (apres observation des donnees)
PRIX_MIN, PRIX_MAX = 20_000, 3_000_000
SURFACE_MIN, SURFACE_MAX = 9, 400
PIECES_MIN, PIECES_MAX = 1, 10
PRIX_M2_MIN, PRIX_M2_MAX = 800, 12_000


def main():
    etapes = {}
    fichiers = sorted(glob.glob(os.path.join(RAW, "dvf_*.csv.gz")))
    if not fichiers:
        sys.exit("Aucun fichier dvf_*.csv.gz dans " + RAW)
    df = pd.concat((pd.read_csv(f, usecols=COLONNES, dtype={"code_postal": "string", "code_commune": "string"}) for f in fichiers), ignore_index=True)
    etapes["lignes_brutes"] = len(df)

    # 1. ventes classiques de logements
    df = df[df["nature_mutation"] == "Vente"]
    df = df[df["type_local"].isin(["Appartement", "Maison"])]
    etapes["apres_filtre_vente_et_logement"] = len(df)

    # 2. une meme vente peut etre repetee sur plusieurs lignes (une par nature de culture) : on regroupe
    cles = ["id_mutation", "id_parcelle", "type_local", "surface_reelle_bati", "nombre_pieces_principales"]
    agg = {c: "first" for c in df.columns if c not in cles + ["surface_terrain"]}
    agg["surface_terrain"] = "sum"
    df = df.groupby(cles, dropna=False, as_index=False).agg(agg)
    etapes["apres_regroupement_des_doublons"] = len(df)

    # 3. on garde les ventes qui portent sur un seul logement (le prix est alors celui du logement)
    taille = df.groupby("id_mutation")["id_mutation"].transform("size")
    df = df[taille == 1]
    etapes["apres_ventes_a_un_seul_logement"] = len(df)

    # 4. valeurs manquantes
    df = df.dropna(subset=["valeur_fonciere", "surface_reelle_bati", "nombre_pieces_principales", "longitude", "latitude"])
    df["surface_terrain"] = df["surface_terrain"].fillna(0)   # appartement : pas de terrain
    etapes["apres_suppression_valeurs_manquantes"] = len(df)

    # 5. valeurs aberrantes
    df["prix_m2"] = df["valeur_fonciere"] / df["surface_reelle_bati"]
    df = df[
        df["valeur_fonciere"].between(PRIX_MIN, PRIX_MAX)
        & df["surface_reelle_bati"].between(SURFACE_MIN, SURFACE_MAX)
        & df["nombre_pieces_principales"].between(PIECES_MIN, PIECES_MAX)
        & df["prix_m2"].between(PRIX_M2_MIN, PRIX_M2_MAX)
    ]
    etapes["apres_suppression_aberrations"] = len(df)

    # 6. variables utiles
    df["date_mutation"] = pd.to_datetime(df["date_mutation"])
    df["annee"] = df["date_mutation"].dt.year
    df["mois"] = df["date_mutation"].dt.month
    df["periode"] = df["date_mutation"].dt.to_period("M").astype(str)
    df["est_maison"] = (df["type_local"] == "Maison").astype(int)
    df = df.drop(columns=["id_parcelle", "nature_mutation"]).sort_values("date_mutation").reset_index(drop=True)

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(REPORT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "dvf_clean.csv"), index=False)

    resume = {
        "etapes": etapes,
        "lignes_finales": len(df),
        "par_annee": {str(k): int(v) for k, v in df.groupby("annee").size().items()},
        "prix_m2_median_par_annee": {str(k): round(float(v)) for k, v in df.groupby("annee")["prix_m2"].median().items()},
        "part_maisons": round(float(df["est_maison"].mean()), 3),
    }
    with open(os.path.join(REPORT, "preprocessing_report.json"), "w", encoding="utf-8") as f:
        json.dump(resume, f, ensure_ascii=False, indent=2)
    print(json.dumps(resume, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
