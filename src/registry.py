"""Gestion des versions du modele : etat, mise en service (promotion) et retour arriere.

  python src/registry.py status
  python src/registry.py promote [--since AAAA-MM-JJ] [--until AAAA-MM-JJ] [--version N]
  python src/registry.py rollback

La version en service porte l'alias "champion" dans MLflow. La promotion compare le candidat au champion sur les
memes ventes recentes et ne remplace le champion que s'il fait mieux. La mise en service copie le modele dans
models/model.joblib, que l'API recharge automatiquement.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from dates import bornes_mois
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

NOM = "prix-immobilier"
FEATURES = ["surface_reelle_bati", "nombre_pieces_principales", "surface_terrain", "est_maison", "longitude", "latitude"]
MODELS = os.getenv("MODELS_DIR", "models")
REPORTS = os.getenv("REPORTS_DIR", "reports")
DATA = os.getenv("CLEAN_DATA", "data/processed/dvf_clean.csv")


def alias(client, nom_alias):
    try:
        return client.get_model_version_by_alias(NOM, nom_alias)
    except MlflowException:
        return None


def mape(version, d):
    modele = mlflow.sklearn.load_model(f"models:/{NOM}/{version}")
    pred = modele.predict(d[FEATURES])
    return float(np.mean(np.abs(d["valeur_fonciere"] - pred) / d["valeur_fonciere"]))


def mettre_en_service(client, version, raison, mape_eval=None):
    """Copie le modele de la version dans models/model.joblib et met a jour les rapports."""
    v = client.get_model_version(NOM, str(version))
    modele = mlflow.sklearn.load_model(f"models:/{NOM}/{v.version}")
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)
    joblib.dump(modele, os.path.join(MODELS, "model.joblib"))
    metriques = mlflow.artifacts.load_dict(f"runs:/{v.run_id}/metrics.json")
    metriques["version_mlflow"] = int(v.version)
    with open(os.path.join(REPORTS, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metriques, f, ensure_ascii=False, indent=2)
    info = {"version": int(v.version), "mise_en_service": datetime.now(timezone.utc).isoformat(), "raison": raison, "mape_evaluation": mape_eval}
    with open(os.path.join(REPORTS, "champion.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"version {v.version} en service ({raison})")


def changer_champion(client, version):
    ancien = alias(client, "champion")
    if ancien is not None and int(ancien.version) != int(version):
        client.set_registered_model_alias(NOM, "precedent", ancien.version)
    client.set_registered_model_alias(NOM, "champion", str(version))


def status(client):
    champion, precedent = alias(client, "champion"), alias(client, "precedent")
    print(f"champion : {champion.version if champion else '-'} | precedent : {precedent.version if precedent else '-'}")
    for v in sorted(client.search_model_versions(f"name='{NOM}'"), key=lambda v: int(v.version)):
        etiquette = "  <- en service" if champion and v.version == champion.version else ""
        print(f"  version {v.version} | fenetre {v.tags.get('fenetre', '?')} | mape test {v.tags.get('test_mape', '?')}{etiquette}")


def promote(client, args):
    versions = client.search_model_versions(f"name='{NOM}'")
    if not versions:
        sys.exit("Aucune version enregistree : lance d'abord train.py")
    candidat = args.version or max(int(v.version) for v in versions)
    champion = alias(client, "champion")
    if champion is None:
        changer_champion(client, candidat)
        mettre_en_service(client, candidat, "premiere mise en service")
        return True
    if int(champion.version) == int(candidat):
        print(f"la version {candidat} est deja en service")
        return False
    d = pd.read_csv(DATA, parse_dates=["date_mutation"])
    d = d[d["date_mutation"] >= args.since]
    if args.until:
        d = d[d["date_mutation"] <= args.until]
    if len(d) < 50:
        sys.exit(f"Pas assez de ventes pour comparer ({len(d)})")
    m_champ, m_cand = mape(champion.version, d), mape(candidat, d)
    print(f"comparaison sur {len(d)} ventes recentes | champion v{champion.version} : mape {m_champ:.4f} | candidat v{candidat} : mape {m_cand:.4f}")
    if m_cand < m_champ:
        changer_champion(client, candidat)
        mettre_en_service(client, candidat, f"meilleur que la v{champion.version} ({m_cand:.4f} contre {m_champ:.4f})", round(m_cand, 4))
        return True
    print("candidat refuse : il ne fait pas mieux que le champion, le champion reste en service")
    return False


def rollback(client):
    precedent, champion = alias(client, "precedent"), alias(client, "champion")
    if precedent is None:
        sys.exit("Aucune version precedente a laquelle revenir")
    client.set_registered_model_alias(NOM, "precedent", champion.version)
    client.set_registered_model_alias(NOM, "champion", precedent.version)
    mettre_en_service(client, precedent.version, f"retour arriere depuis la v{champion.version}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("commande", choices=["status", "promote", "rollback"])
    p.add_argument("--month", help="compare le candidat et le champion sur les ventes de ce mois (ex. 2024-03)")
    p.add_argument("--since", default="2024-01-01")
    p.add_argument("--until")
    p.add_argument("--version", type=int)
    args = p.parse_args()
    if args.month:
        args.since, args.until = bornes_mois(args.month)
    if not os.getenv("MLFLOW_TRACKING_URI"):
        sys.exit("MLFLOW_TRACKING_URI n'est pas defini")
    client = MlflowClient()
    {"status": lambda: status(client), "promote": lambda: promote(client, args), "rollback": lambda: rollback(client)}[args.commande]()


if __name__ == "__main__":
    main()
