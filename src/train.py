"""Entrainement du modele de prix immobilier (Essonne, DVF).

Reference (entrainement + test) : ventes 2022-2023.
Production simulee : ventes 2024 et 2025, jamais vues par le modele.
Sortie : models/model.joblib, reports/metrics.json, reports/model_comparison.csv
"""
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/processed/dvf_clean.csv"
MODELS = sys.argv[2] if len(sys.argv) > 2 else "models"
REPORT = sys.argv[3] if len(sys.argv) > 3 else "reports"

FEATURES = ["surface_reelle_bati", "nombre_pieces_principales", "surface_terrain", "est_maison", "longitude", "latitude"]
CIBLE = "valeur_fonciere"
SEED = 42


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
    df = pd.read_csv(DATA, parse_dates=["date_mutation"])
    ref = df[df["annee"].isin([2022, 2023])]
    X, y = ref[FEATURES], ref[CIBLE]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"entrainement : {len(X_tr)} ventes, test : {len(X_te)} ventes")

    candidats = {
        "reference_naive (mediane du prix au m2)": None,
        "regression_ridge": avec_log(make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        "foret_aleatoire": avec_log(RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=SEED)),
        "gradient_boosting_defaut": avec_log(HistGradientBoostingRegressor(random_state=SEED)),
    }
    lignes, modeles = [], {}

    # reference naive : prix median au m2 x surface
    pm2 = float((y_tr / X_tr["surface_reelle_bati"]).median())
    pred = X_te["surface_reelle_bati"] * pm2
    lignes.append({"modele": "reference_naive (mediane du prix au m2)", **metriques(y_te, pred)})

    for nom, m in candidats.items():
        if m is None:
            continue
        t = time.time()
        m.fit(X_tr, y_tr)
        lignes.append({"modele": nom, **metriques(y_te, m.predict(X_te))})
        modeles[nom] = m
        print(f"{nom} : {time.time() - t:.0f} s")

    # reglage des hyperparametres du gradient boosting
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
        n_iter=20, cv=3, scoring="neg_mean_absolute_error", random_state=SEED, n_jobs=-1,
    )
    recherche.fit(X_tr, y_tr)
    final = recherche.best_estimator_
    lignes.append({"modele": "gradient_boosting_regle", **metriques(y_te, final.predict(X_te))})
    print(f"reglage : {time.time() - t:.0f} s, meilleurs parametres : {recherche.best_params_}")

    comparaison = pd.DataFrame(lignes)
    os.makedirs(REPORT, exist_ok=True)
    os.makedirs(MODELS, exist_ok=True)
    comparaison.to_csv(os.path.join(REPORT, "model_comparison.csv"), index=False)
    print(comparaison.to_string(index=False))

    # le modele est-il toujours bon sur les annees suivantes ? (production simulee)
    suivi = {}
    for annee in (2024, 2025):
        d = df[df["annee"] == annee]
        suivi[str(annee)] = metriques(d[CIBLE], final.predict(d[FEATURES]))
    print("sur 2024 et 2025 :", suivi)

    imp = permutation_importance(final, X_te, y_te, n_repeats=3, random_state=SEED, scoring="neg_mean_absolute_error", n_jobs=-1)
    importance = {f: round(float(v), 1) for f, v in sorted(zip(FEATURES, imp.importances_mean), key=lambda t: -t[1])}

    resultat = {
        "algorithme": "HistGradientBoostingRegressor (cible en log)",
        "features": FEATURES,
        "meilleurs_parametres": {k.replace("regressor__", ""): v for k, v in recherche.best_params_.items()},
        "test_reference_2022_2023": metriques(y_te, final.predict(X_te)),
        "production_simulee": suivi,
        "importance_des_variables": importance,
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
    }
    with open(os.path.join(REPORT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(resultat, f, ensure_ascii=False, indent=2)
    joblib.dump(final, os.path.join(MODELS, "model.joblib"))
    print("modele enregistre dans", os.path.join(MODELS, "model.joblib"))


if __name__ == "__main__":
    main()
