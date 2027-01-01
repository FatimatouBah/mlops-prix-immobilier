"""Simule la production : rejoue les ventes d'un mois vers l'API, comme si des clients l'interrogeaient.

  python src/simulate.py --month 2024-03

Pour chaque vente, on appelle l'API, puis on garde la prediction a cote du prix reellement constate
(connu plus tard dans la vraie vie). Resultat : data/production/<mois>.csv
"""
import argparse
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pandas as pd

FEATURES = ["surface_reelle_bati", "nombre_pieces_principales", "surface_terrain", "est_maison", "longitude", "latitude"]


def appeler(client, url, ligne):
    corps = {
        "type_bien": "maison" if ligne["est_maison"] == 1 else "appartement",
        "surface": float(ligne["surface_reelle_bati"]),
        "pieces": int(ligne["nombre_pieces_principales"]),
        "surface_terrain": float(min(ligne["surface_terrain"], 20000)),
        "longitude": float(ligne["longitude"]),
        "latitude": float(ligne["latitude"]),
    }
    debut = time.perf_counter()
    try:
        r = client.post(url + "/predict", json=corps, timeout=30)
    except httpx.HTTPError as e:
        return ("erreur", type(e).__name__)
    duree = (time.perf_counter() - debut) * 1000
    if r.status_code != 200:
        return ("rejet", r.status_code, r.text[:200])
    j = r.json()
    return j["prix_estime"], j["version_modele"], duree


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--month", required=True, help="mois a rejouer, ex. 2024-03")
    p.add_argument("--data", default="data/processed/dvf_clean.csv")
    p.add_argument("--out", default="data/production")
    p.add_argument("--api", default=os.getenv("API_URL", "http://api:8000"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()

    df = pd.read_csv(a.data)
    mois = df[df["periode"] == a.month].reset_index(drop=True)
    if mois.empty:
        raise SystemExit(f"Aucune vente pour {a.month}")
    print(f"{len(mois)} ventes a rejouer pour {a.month} vers {a.api}")

    debut = time.perf_counter()
    with httpx.Client() as client, ThreadPoolExecutor(max_workers=a.workers) as pool:
        resultats = list(pool.map(lambda i: appeler(client, a.api, mois.loc[i]), range(len(mois))))
    total = time.perf_counter() - debut

    ok = [i for i, r in enumerate(resultats) if r[0] not in ("erreur", "rejet")]
    rejetees = len(mois) - len(ok)
    if rejetees:
        from collections import Counter
        raisons = Counter(str(r[1:]) [:150] for r in resultats if r[0] in ("erreur", "rejet"))
        print("ventes refusees par l'API :", dict(raisons.most_common(3)))
    sortie = mois.loc[ok].copy()
    sortie["prediction"] = [resultats[i][0] for i in ok]
    sortie["version_modele"] = [resultats[i][1] for i in ok]
    sortie["latence_ms"] = [resultats[i][2] for i in ok]
    os.makedirs(a.out, exist_ok=True)
    chemin = os.path.join(a.out, f"{a.month}.csv")
    sortie.to_csv(chemin, index=False)

    lat = sorted(sortie["latence_ms"])
    p95 = lat[int(0.95 * (len(lat) - 1))] if lat else 0
    print(f"{len(ok)} predictions en {total:.1f} s ({len(ok) / total:.0f} requetes/s) | latence mediane {statistics.median(lat):.0f} ms, p95 {p95:.0f} ms | {rejetees} rejetees")
    print("enregistre :", chemin)


if __name__ == "__main__":
    main()
