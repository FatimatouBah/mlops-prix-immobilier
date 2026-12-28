import csv, gzip, os, sys
from collections import Counter

dossier = sys.argv[1] if len(sys.argv) > 1 else "."
for nom in sorted(f for f in os.listdir(dossier) if f.startswith("dvf_") and f.endswith(".csv.gz")):
    n = 0
    types, natures = Counter(), Counter()
    manquants = Counter()
    suivis = ["valeur_fonciere", "surface_reelle_bati", "nombre_pieces_principales", "surface_terrain", "latitude"]
    with gzip.open(os.path.join(dossier, nom), "rt", encoding="utf-8", newline="") as f:
        lecteur = csv.DictReader(f)
        colonnes = lecteur.fieldnames
        for ligne in lecteur:
            n += 1
            types[ligne.get("type_local", "")] += 1
            natures[ligne.get("nature_mutation", "")] += 1
            for c in suivis:
                if not ligne.get(c):
                    manquants[c] += 1
    print("=" * 60)
    print(nom, "-", n, "lignes")
    if nom.endswith("2022.csv.gz"):
        print("colonnes :", ", ".join(colonnes))
    print("type_local :", dict(types.most_common(6)))
    print("nature_mutation :", dict(natures.most_common(5)))
    print("manquants (%) :", {c: round(100 * manquants[c] / n) for c in suivis})
