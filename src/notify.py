"""Compte rendu du suivi mensuel : affiche le resume et envoie un e-mail en cas d'alerte.

L'e-mail n'est envoye que si GMAIL_USER, GMAIL_APP_PASSWORD et ALERT_TO sont definis (fichier .env, jamais publie).
"""
import argparse
import json
import os
import smtplib
import ssl
from email.message import EmailMessage


def lire(chemin):
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as f:
            return json.load(f)
    return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--month", required=True)
    p.add_argument("--reports", default="reports")
    a = p.parse_args()

    st = lire(os.path.join(a.reports, "monitoring", "status.json"))
    champion = lire(os.path.join(a.reports, "champion.json"))
    if st.get("mois") != a.month:
        raise SystemExit(f"Pas de resultat de suivi pour {a.month}")

    en_service = f"v{champion.get('version', '?')}"
    if not st["reentrainement_necessaire"]:
        decision = f"Aucune alerte : le modele {en_service} reste en service."
    elif en_service != st["version_modele"]:
        decision = f"Alerte -> modele reentraine, la version {en_service} remplace {st['version_modele']} ({champion.get('raison')})."
    else:
        decision = f"Alerte -> modele reentraine, mais le candidat ne fait pas mieux : {en_service} reste en service."

    causes = []
    if st["alerte_performance"]:
        causes.append(f"erreur relative {st['mape']:.1%} > seuil {st['seuil_mape']:.1%}")
    if st["alerte_derive"]:
        causes.append("derive des donnees (" + ", ".join(st["colonnes_en_derive"]) + ")")
    texte = (
        f"Suivi du modele de prix immobilier - {a.month}\n\n"
        f"Ventes analysees : {st['n_ventes']}\n"
        f"Erreur relative moyenne : {st['mape']:.1%} (seuil {st['seuil_mape']:.1%})\n"
        f"Biais moyen : {st['biais_moyen']:+.1%}\n"
        f"Erreur absolue moyenne : {st['mae']} EUR\n"
        f"Colonnes en derive : {', '.join(st['colonnes_en_derive']) or 'aucune'}\n"
        f"Causes de l'alerte : {'; '.join(causes) or 'aucune'}\n\n"
        f"Decision : {decision}\n"
    )
    print(texte)

    user, mdp, dest = os.getenv("GMAIL_USER"), os.getenv("GMAIL_APP_PASSWORD"), os.getenv("ALERT_TO")
    if st["reentrainement_necessaire"] and user and mdp and dest:
        msg = EmailMessage()
        msg["Subject"] = f"[Immobilier] Alerte modele - {a.month}"
        msg["From"], msg["To"] = user, dest
        msg.set_content(texte)
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context()) as s:
            s.login(user, mdp)
            s.send_message(msg)
        print("e-mail d'alerte envoye")
    elif st["reentrainement_necessaire"]:
        print("(e-mail non envoye : identifiants absents)")


if __name__ == "__main__":
    main()
