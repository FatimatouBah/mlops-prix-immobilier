"""Entrainement du modele de prix immobilier (Essonne, DVF).

Le modele est entraine sur une fenetre de dates (par defaut 2022-2023). Les ventes posterieures a la fenetre
servent a mesurer comment il vieillit. Le candidat est ecrit dans models/candidate.joblib et, si MLFLOW_TRACKING_URI
est defini, enregistre comme nouvelle version dans le registre MLflow (la mise en service se fait avec registry.py).
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from dates import fenetre_avant
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["surface_reelle_bati", "nombre_pieces_principales", "surface_terrain", "est_maison", "longitude", "latitude"]
CIBLE = "valeur_fonciere"
SEED = 42
NOM_MODELE = "prix-immobilier"
N_JOBS = int(os.getenv("TRAIN_N_JOBS", "-1"))   # 1 = pas de processus en parallele (utilise dans Airflow)


def metriques(y, pred):
    return {
        "mae": round(float(mean_absolute_error(y, pred))),
        "rmse": round(float(np.sqrt(mean_squared_error(y, pred)))),
        "mediane_erreur": round(float(median_absolute_error(y, pred))),
        "r2": round(float(r2_score(y, pred)), 4),
        "mape": round(float(np.mean(np.abs(y - pred) / y)), 4),
    }


def avec_log(modele):
    # le prix est tres asymetrique : on apprend sur son logarithme
    return TransformedTargetRegressor(regressor=modele, func=np.log1p, inverse_func=np.expm1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/dvf_clean.csv")
    p.add_argument("--models", default="models")
    p.add_argument("--reports", default="reports")
    p.add_argument("--start", default="2022-01-01", help="debut de la fenetre d'entrainement")
    p.add_argument("--end", default="2023-12-31", help="fin de la fenetre d'entrainement")
    p.add_argument("--before-month", help="entraine sur les mois qui precedent ce mois (ex. 2024-03), au lieu de --start/--end")
    p.add_argument("--months", type=int, default=24, help="longueur de la fenetre glissante, en mois")
    p.add_argument("--n-iter", type=int, default=20, help="essais pour le reglage des hyperparametres")
    a = p.parse_args()
    if a.before_month:
        a.start, a.end = fenetre_avant(a.before_month, a.months)

    df = pd.read_csv(a.data, parse_dates=["date_mutation"])
    ref = df[(df["date_mutation"] >= a.start) & (df["date_mutation"] <= a.end)]
    X, y = ref[FEATURES], ref[CIBLE]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"fenetre {a.start} -> {a.end} | entrainement : {len(X_tr)} ventes, test : {len(X_te)} ventes")

    lignes = []
    pm2 = float((y_tr / X_tr["surface_reelle_bati"]).median())
    lignes.append({"modele": "reference_naive (mediane du prix au m2)", **metriques(y_te, X_te["surface_reelle_bati"] * pm2)})
    candidats = {
        "regression_ridge": avec_log(make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        "foret_aleatoire": avec_log(RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=N_JOBS, random_state=SEED)),
        "gradient_boosting_defaut": avec_log(HistGradientBoostingRegressor(random_state=SEED)),
    }
    for nom, m in candidats.items():
        t = time.time()
        m.fit(X_tr, y_tr)
        lignes.append({"modele": nom, **metriques(y_te, m.predict(X_te))})
        print(f"{nom} : {time.time() - t:.0f} s")

    t = time.time()
    recherche = RandomizedSearchCV(
        avec_log(HistGradientBoostingRegressor(random_state=SEED)),
        param_distributions={
            "regressor__learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
            "regressor__max_iter": [200, 400, 600],
            "regressor__max_leaf_nodes": [15, 31, 63],
            "regressor__min_samples_leaf": [10, 20, 40],
            "regressor__l2_regularization": [0.0, 0.1, 1.0],
        },
        n_iter=a.n_iter, cv=3, scoring="neg_mean_absolute_error", random_state=SEED, n_jobs=N_JOBS,
    )
    recherche.fit(X_tr, y_tr)
    final = recherche.best_estimator_
    test = metriques(y_te, final.predict(X_te))
    lignes.append({"modele": "gradient_boosting_regle", **test})
    print(f"reglage : {time.time() - t:.0f} s, meilleurs parametres : {recherche.best_params_}")

    comparaison = pd.DataFrame(lignes)
    os.makedirs(a.reports, exist_ok=True)
    os.makedirs(a.models, exist_ok=True)
    comparaison.to_csv(os.path.join(a.reports, "model_comparison.csv"), index=False)
    print(comparaison.to_string(index=False))

    # vieillissement : performance sur les annees posterieures a la fenetre d'entrainement
    suivi = {}
    apres = df[df["date_mutation"] > a.end]
    for annee, d in apres.groupby("annee"):
        suivi[str(annee)] = metriques(d[CIBLE], final.predict(d[FEATURES]))
    print("apres la fenetre d'entrainement :", suivi)

    imp = permutation_importance(final, X_te, y_te, n_repeats=3, random_state=SEED, scoring="neg_mean_absolute_error", n_jobs=N_JOBS)
    importance = {f: round(float(v), 1) for f, v in sorted(zip(FEATURES, imp.importances_mean), key=lambda t: -t[1])}
    params = {k.replace("regressor__", ""): v for k, v in recherche.best_params_.items()}
    resultat = {
        "algorithme": "HistGradientBoostingRegressor (cible en log)",
        "fenetre_entrainement": [a.start, a.end],
        "features": FEATURES,
        "meilleurs_parametres": params,
        "test_reference_2022_2023": test,   # cle historique : test sur 20 % de la fenetre
        "production_simulee": suivi,
        "importance_des_variables": importance,
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
    }
    chemin_modele = os.path.join(a.models, "candidate.joblib")
    joblib.dump(final, chemin_modele)
    with open(os.path.join(a.reports, "candidate_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(resultat, f, ensure_ascii=False, indent=2)
    print("candidat enregistre :", chemin_modele)

    if os.getenv("MLFLOW_TRACKING_URI"):
        import mlflow
        import mlflow.sklearn
        from mlflow.tracking import MlflowClient
        mlflow.set_experiment("prix-immobilier")
        with mlflow.start_run(run_name=f"train_{a.start}_{a.end}") as run:
            mlflow.log_params({**params, "debut": a.start, "fin": a.end, "n_train": len(X_tr)})
            mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
            for annee, m in suivi.items():
                mlflow.log_metrics({f"apres_{annee}_{k}": v for k, v in m.items()})
            mlflow.log_dict(resultat, "metrics.json")
            mlflow.sklearn.log_model(final, "model", registered_model_name=NOM_MODELE, input_example=X_tr.head(3))
            client = MlflowClient()
            for v in client.search_model_versions(f"run_id='{run.info.run_id}'"):
                client.set_model_version_tag(NOM_MODELE, v.version, "fenetre", f"{a.start}..{a.end}")
                client.set_model_version_tag(NOM_MODELE, v.version, "test_mape", str(test["mape"]))
                print(f"version {v.version} enregistree dans MLflow ({NOM_MODELE})")


if __name__ == "__main__":
    main()
