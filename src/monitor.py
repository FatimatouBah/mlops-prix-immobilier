"""Suivi du modele en production : performance reelle et derive des donnees (Evidently).

  python src/monitor.py --month 2024-03 [--window 3]

Lit data/production/<mois>.csv (produit par simulate.py), le compare aux donnees d'entrainement et ecrit :
  reports/monitoring/<mois>.html   rapport Evidently
  reports/monitoring/status.json   derniere decision (utilisee par le reentrainement)
  reports/monitoring/history.csv   historique mois par mois
Une alerte est levee si l'erreur relative depasse le seuil OU si le prix au m2 a derive.
"""
import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, RegressionPreset
from evidently.report import Report

FEATURES = ["surface_reelle_bati", "nombre_pieces_principales", "surface_terrain", "est_maison", "longitude", "latitude"]
DRIFT_COLS = FEATURES + ["prix_m2"]
RATIO_MAPE = float(os.getenv("SEUIL_RATIO_MAPE", "1.10"))   # alerte si l'erreur depasse de 10 % celle du test
SEUIL_DERIVE = float(os.getenv("SEUIL_PART_COLONNES_EN_DERIVE", "0.3"))


def mois_precedents(mois, n):
    fin = pd.Period(mois, freq="M")
    return [str(fin - i) for i in range(n - 1, -1, -1)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--month", required=True)
    p.add_argument("--window", type=int, default=1, help="nombre de mois regroupes pour l'analyse")
    p.add_argument("--data", default="data/processed/dvf_clean.csv")
    p.add_argument("--production", default="data/production")
    p.add_argument("--reports", default="reports")
    p.add_argument("--model", default="models/model.joblib")
    a = p.parse_args()

    fichiers = [os.path.join(a.production, f"{m}.csv") for m in mois_precedents(a.month, a.window)]
    manquants = [f for f in fichiers if not os.path.exists(f)]
    if manquants:
        sys.exit("Fichiers de production absents (lance d'abord simulate.py) : " + ", ".join(manquants))
    courant = pd.concat([pd.read_csv(f) for f in fichiers], ignore_index=True)

    with open(os.path.join(a.reports, "metrics.json"), encoding="utf-8") as f:
        ref_info = json.load(f)
    debut, fin = ref_info.get("fenetre_entrainement", ["2022-01-01", "2023-12-31"])
    mape_ref = ref_info["test_reference_2022_2023"]["mape"]
    seuil_mape = round(mape_ref * RATIO_MAPE, 4)

    tout = pd.read_csv(a.data, parse_dates=["date_mutation"])
    reference = tout[(tout["date_mutation"] >= debut) & (tout["date_mutation"] <= fin)]
    reference = reference.sample(min(5000, len(reference)), random_state=0).copy()
    reference["prediction"] = joblib.load(a.model).predict(reference[FEATURES])

    cible = "valeur_fonciere"
    colonnes = DRIFT_COLS + [cible, "prediction"]
    mapping = ColumnMapping(target=cible, prediction="prediction", numerical_features=DRIFT_COLS)
    rapport = Report(metrics=[DataDriftPreset(columns=DRIFT_COLS), RegressionPreset()])
    rapport.run(reference_data=reference[colonnes], current_data=courant[colonnes], column_mapping=mapping)
    os.makedirs(os.path.join(a.reports, "monitoring"), exist_ok=True)
    rapport.save_html(os.path.join(a.reports, "monitoring", f"{a.month}.html"))

    # indicateurs
    drift = next(m["result"] for m in rapport.as_dict()["metrics"] if m["metric"] == "DatasetDriftMetric")
    table = next(m["result"] for m in rapport.as_dict()["metrics"] if m["metric"] == "DataDriftTable")
    colonnes_derive = [c for c, v in table["drift_by_columns"].items() if v["drift_detected"]]
    erreur_rel = (courant["prediction"] - courant[cible]) / courant[cible]
    mape = float(erreur_rel.abs().mean())
    biais = float(erreur_rel.mean())
    prix_derive = "prix_m2" in colonnes_derive
    alerte_perf = mape > seuil_mape
    alerte_derive = prix_derive or drift["share_of_drifted_columns"] >= SEUIL_DERIVE

    statut = {
        "mois": a.month, "fenetre_mois": a.window, "n_ventes": int(len(courant)),
        "version_modele": ",".join(sorted(courant["version_modele"].astype(str).unique())),
        "mape": round(mape, 4), "seuil_mape": seuil_mape, "mape_test_reference": mape_ref,
        "biais_moyen": round(biais, 4),
        "mae": round(float((courant["prediction"] - courant[cible]).abs().mean())),
        "latence_mediane_ms": round(float(courant["latence_ms"].median()), 1) if "latence_ms" in courant else None,
        "part_colonnes_en_derive": round(float(drift["share_of_drifted_columns"]), 3),
        "colonnes_en_derive": colonnes_derive,
        "alerte_performance": bool(alerte_perf), "alerte_derive": bool(alerte_derive),
        "reentrainement_necessaire": bool(alerte_perf or alerte_derive),
    }
    with open(os.path.join(a.reports, "monitoring", "status.json"), "w", encoding="utf-8") as f:
        json.dump(statut, f, ensure_ascii=False, indent=2)
    historique = os.path.join(a.reports, "monitoring", "history.csv")
    ligne = pd.DataFrame([{k: (",".join(v) if isinstance(v, list) else v) for k, v in statut.items()}])
    if os.path.exists(historique):
        ancien = pd.read_csv(historique)
        ligne = pd.concat([ancien[ancien["mois"] != a.month], ligne], ignore_index=True)
    ligne.to_csv(historique, index=False)

    print(f"mois {a.month} (fenetre {a.window}) | {len(courant)} ventes | modele {statut['version_modele']}")
    print(f"erreur relative : {mape:.1%} (seuil {seuil_mape:.1%}) | biais : {biais:+.1%} | MAE : {statut['mae']} EUR")
    print(f"derive : {drift['share_of_drifted_columns']:.0%} des colonnes ({', '.join(colonnes_derive) or 'aucune'})")
    print("ALERTE : reentrainement necessaire" if statut["reentrainement_necessaire"] else "OK : modele conforme")


if __name__ == "__main__":
    main()
