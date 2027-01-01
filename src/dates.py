"""Calculs de fenetres de dates (mois)."""
import pandas as pd


def fenetre_avant(mois, n=24):
    """Les n mois qui precedent `mois` : (premier jour, dernier jour)."""
    m = pd.Period(mois, freq="M")
    return str((m - n).start_time.date()), str((m - 1).end_time.date())


def bornes_mois(mois):
    """Premier et dernier jour du mois."""
    m = pd.Period(mois, freq="M")
    return str(m.start_time.date()), str(m.end_time.date())
