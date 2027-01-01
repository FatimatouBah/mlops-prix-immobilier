# Prédiction du prix de l'immobilier en Essonne : pipeline MLOps

Pipeline complet autour d'un modèle de régression qui estime le prix de vente d'un appartement ou d'une maison en Essonne (91) à partir des ventes déclarées (DVF, 2022-2025) : API, CI/CD, monitoring, réentraînement automatique, versionnage avec retour arrière.

![Architecture](docs/schema_architecture.png)

## Contenu

| Dossier / fichier | Rôle |
|---|---|
| `ranger_dvf.py`, `explorer_dvf.py` | Rangement et exploration rapide des fichiers DVF |
| `src/prepare.py` | Nettoyage des données DVF |
| `src/train.py` | Entraînement, réglage, évaluation, enregistrement dans MLflow |
| `src/registry.py` | Statut, promotion et retour arrière des versions du modèle |
| `src/api.py` | API FastAPI (`/health`, `/model-info`, `/predict`) |
| `src/simulate.py` | Rejoue un mois de ventes vers l'API |
| `src/monitor.py` | Rapport Evidently et alertes |
| `src/notify.py` | Compte rendu et e-mail d'alerte (facultatif) |
| `dags/retrain_immo.py` | DAG Airflow de réentraînement |
| `tests/` | Tests automatiques (pytest) |
| `.github/workflows/ci-cd.yml` | Tests, construction et publication de l'image |
| `docs/API.md` | Guide de l'API |

## Prérequis

- Docker Desktop
- Git

## Installation

1. Cloner le dépôt puis ouvrir un terminal dans le dossier.
2. Télécharger les fichiers DVF géolocalisés du département 91 (années 2022 à 2025, format `.csv.gz`) sur data.gouv.fr et les placer dans `data/`, puis les renommer automatiquement en `dvf_<année>.csv.gz` :

```
python ranger_dvf.py data
```
3. Construire les images :

```
docker compose build
```

## Utilisation

Préparer les données et entraîner le premier modèle :

```
docker compose run --rm app python src/prepare.py
docker compose run --rm app python src/train.py
```

Démarrer MLflow, l'API et Airflow :

```
docker compose up -d mlflow api airflow
```

Enregistrer le premier modèle comme champion :

```
docker compose run --rm app python src/registry.py promote
docker compose run --rm app python src/registry.py status
```

Services disponibles :

- API et documentation : http://localhost:8000/docs
- MLflow : http://localhost:5000
- Airflow : http://localhost:8080 (compte de démonstration `admin` / `admin`, local uniquement)

## Simuler la production et surveiller

```
docker compose run --rm app python src/simulate.py --month 2024-01
docker compose run --rm app python src/monitor.py --month 2024-01
```

Les rapports sont écrits dans `reports/monitoring/` (`2024-01.html`, `status.json`, `history.csv`).

Une alerte est levée si l'erreur relative dépasse 1,10 fois celle du test, si au moins 30 % des variables dérivent, ou si le prix au m² dérive.

## Réentraînement automatique

Dans Airflow, déclencher le DAG `retrain_immo` avec le paramètre `month` (par exemple `2024-06`). Les tâches : collecter, surveiller, décider, réentraîner, promouvoir, notifier. Le candidat est entraîné sur les 24 mois précédant le mois étudié. Il remplace le champion uniquement s'il fait strictement mieux sur ce mois ; l'API recharge alors le modèle sans redémarrage.

## Versionnage et retour arrière

```
docker compose run --rm app python src/registry.py status
docker compose run --rm app python src/registry.py rollback
```

L'alias MLflow `champion` désigne la version en service, `precedent` la version de repli. Chaque retour arrière échange les deux ; la version servie est visible sur `/health`.

## Tests

```
docker compose run --rm app python -m pytest -q
```

Les tests couvrent l'API, la préparation, les dates et un seuil de qualité du modèle (erreur relative ≤ 25 %, R² ≥ 0,60).

## CI/CD

À chaque `push` sur `main`, GitHub Actions lance les tests, construit l'image, vérifie qu'elle répond (`/health`, `/predict`), puis la publie sur GitHub Packages : `ghcr.io/fatimatoubah/mlops-prix-immobilier`.

## Alertes par e-mail (facultatif)

Copier `.env.example` en `.env` et renseigner `GMAIL_USER`, `GMAIL_APP_PASSWORD` (mot de passe d'application) et `ALERT_TO`. Le fichier `.env` reste local et n'est jamais versionné.

## Limites

Voir la section 7 du rapport : prix réels publiés avec retard, six variables seulement, Airflow en configuration de démonstration, seuils fixés sur quelques mois.
