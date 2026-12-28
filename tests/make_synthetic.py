"""Genere de faux fichiers DVF (memes colonnes) pour tester le code sans les vraies donnees."""
import gzip, random, sys, os
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
cols = ("id_mutation,date_mutation,numero_disposition,nature_mutation,valeur_fonciere,adresse_numero,adresse_suffixe,adresse_nom_voie,adresse_code_voie,code_postal,code_commune,nom_commune,code_departement,ancien_code_commune,ancien_nom_commune,id_parcelle,ancien_id_parcelle,numero_volume,lot1_numero,lot1_surface_carrez,lot2_numero,lot2_surface_carrez,lot3_numero,lot3_surface_carrez,lot4_numero,lot4_surface_carrez,lot5_numero,lot5_surface_carrez,nombre_lots,code_type_local,type_local,surface_reelle_bati,nombre_pieces_principales,code_nature_culture,nature_culture,code_nature_culture_speciale,nature_culture_speciale,surface_terrain,longitude,latitude").split(",")
random.seed(1)
for annee in (2022, 2023, 2024, 2025):
    with gzip.open(os.path.join(out, f"dvf_{annee}.csv.gz"), "wt", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for i in range(3000):
            r = dict.fromkeys(cols, "")
            maison = random.random() < 0.4
            surf = random.randint(20, 200) if maison else random.randint(15, 110)
            m2 = random.gauss(3200 + (annee - 2022) * 150 + (500 if maison else 0), 600)
            prix = round(surf * m2)
            r.update(id_mutation=f"{annee}-{i}", date_mutation=f"{annee}-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
                     nature_mutation=random.choice(["Vente"] * 9 + ["Echange"]), valeur_fonciere=str(prix),
                     code_postal="91260", code_commune="91326", nom_commune="Juvisy-sur-Orge", id_parcelle=f"P{i}",
                     type_local="Maison" if maison else "Appartement", surface_reelle_bati=str(surf),
                     nombre_pieces_principales=str(max(1, surf // 25)), surface_terrain=str(random.randint(100, 800)) if maison else "",
                     longitude=str(2.35 + random.random() / 10), latitude=str(48.65 + random.random() / 10))
            if random.random() < 0.05:
                r["surface_reelle_bati"] = ""
            f.write(",".join(r[c] for c in cols) + "\n")
            if random.random() < 0.3:   # ligne de dependance dans la meme vente
                r2 = dict.fromkeys(cols, ""); r2.update(id_mutation=r["id_mutation"], date_mutation=r["date_mutation"], nature_mutation="Vente",
                    valeur_fonciere=r["valeur_fonciere"], id_parcelle=r["id_parcelle"], type_local="Dépendance")
                f.write(",".join(r2[c] for c in cols) + "\n")
            if random.random() < 0.1:   # doublon (autre nature de culture)
                f.write(",".join(r[c] for c in cols) + "\n")
