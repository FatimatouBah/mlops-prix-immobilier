import csv, gzip, os, sys
from collections import Counter

dossier = sys.argv[1] if len(sys.argv) > 1 else "."
fichiers = [f for f in os.listdir(dossier) if f.endswith(".csv.gz") and not f.startswith("dvf_")]
if not fichiers:
    print("Aucun fichier a ranger.")
for nom in sorted(fichiers):
    chemin = os.path.join(dossier, nom)
    annees = Counter()
    with gzip.open(chemin, "rt", encoding="utf-8", newline="") as f:
        for i, ligne in enumerate(csv.DictReader(f)):
            annees[ligne["date_mutation"][:4]] += 1
            if i >= 2000:
                break
    annee = annees.most_common(1)[0][0]
    cible = os.path.join(dossier, f"dvf_{annee}.csv.gz")
    if os.path.exists(cible):
        print(f"{nom} : annee {annee} deja presente, fichier laisse tel quel")
        continue
    os.rename(chemin, cible)
    print(f"{nom} -> dvf_{annee}.csv.gz")
