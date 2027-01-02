# Guide de l'API

Base : `http://localhost:8000`. Documentation interactive : `/docs`. Schéma OpenAPI : `/openapi.json`.

## GET /health

État du service et version du modèle en service.

```json
{"status": "ok", "version_modele": "v5"}
```

## GET /model-info

Version en service, variables utilisées et, lorsque disponibles, algorithme et performance mesurée sur le jeu de test.

## POST /predict

Estime le prix d'un logement.

| Champ | Type | Valeurs acceptées | Description |
|---|---|---|---|
| `type_bien` | texte | `appartement`, `maison` | Type de bien |
| `surface` | nombre | 9 à 400 | Surface habitable en m² |
| `pieces` | entier | 1 à 10 | Nombre de pièces principales |
| `surface_terrain` | nombre | 0 à 20 000 | Terrain en m² (0 pour un appartement) |
| `longitude` | nombre | 1,8 à 2,7 | Longitude |
| `latitude` | nombre | 48,3 à 48,8 | Latitude |

Requête :

```json
{
  "type_bien": "appartement",
  "surface": 62,
  "pieces": 3,
  "surface_terrain": 0,
  "longitude": 2.37,
  "latitude": 48.69
}
```

Réponse (valeurs données à titre d'exemple) :

```json
{"prix_estime": 196668, "prix_m2": 3172, "version_modele": "v5"}
```

Exemple avec curl :

```
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"type_bien":"appartement","surface":62,"pieces":3,"surface_terrain":0,"longitude":2.37,"latitude":48.69}'
```

## Erreurs

Une valeur hors des bornes renvoie `422` avec le champ en cause. Chaque prédiction est consignée dans `data/predictions_log.jsonl`, ce qui alimente le monitoring.
