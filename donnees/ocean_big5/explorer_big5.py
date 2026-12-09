"""
Exploration de la base Open Psychometrics « BIG5 » (IPIP-50, ~19 700 répondants, c. 2012).

- Nettoyage : âge plausible, aucune réponse manquante, pas de réponses toutes identiques.
- Scores des 5 traits (moyenne des 10 items, items inversés retournés), échelle 1 à 5.
- Effectifs par pays / âge / sexe, en particulier pour la France.
- Comparaison avec les hypothèses actuelles de agent/personas.py
  (matrice de corrélations, décalages selon l'âge et le sexe).

Usage : python donnees/ocean_big5/explorer_big5.py
"""

import os
import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
DONNEES = os.path.join(ICI, "BIG5", "data.csv")

TRAITS = ["ouverture", "conscienciosite", "extraversion", "agreabilite", "nevrosisme"]
LETTRE = {"ouverture": "O", "conscienciosite": "C", "extraversion": "E",
          "agreabilite": "A", "nevrosisme": "N"}
# Items inversés de l'IPIP-50 (clé officielle de l'IPIP)
INVERSES = {
    "E": [2, 4, 6, 8, 10],
    "N": [2, 4],
    "A": [1, 3, 5, 7],
    "C": [2, 4, 6, 8],
    "O": [2, 4, 6],
}

# Hypothèses actuelles du projet (agent/personas.py), pour comparaison
CORR_PROJET = np.array([
    [1.00, 0.10, 0.25, 0.10, -0.10],
    [0.10, 1.00, 0.15, 0.25, -0.30],
    [0.25, 0.15, 1.00, 0.15, -0.25],
    [0.10, 0.25, 0.15, 1.00, -0.25],
    [-0.10, -0.30, -0.25, -0.25, 1.00],
])
DECALAGE_AGE_PROJET = {
    "18-29": [+0.10, -0.20, +0.05, -0.10, +0.10],
    "30-59": [0.00, 0.00, 0.00, 0.00, 0.00],
    "60+": [-0.15, +0.25, -0.05, +0.25, -0.20],
}
DECALAGE_SEXE_PROJET = {
    "homme": [0.00, -0.05, -0.05, -0.15, -0.15],
    "femme": [0.00, +0.05, +0.05, +0.15, +0.15],
}


def charger():
    df = pd.read_csv(DONNEES, sep="\t")
    n0 = len(df)
    items = [f"{l}{i}" for l in "ENACO" for i in range(1, 11)]
    df = df[(df[items] > 0).all(axis=1)]                       # aucune réponse manquante
    n1 = len(df)
    df = df[(df["age"] >= 18) & (df["age"] <= 99)]              # adultes, âge plausible
    n2 = len(df)
    df = df[df[items].std(axis=1) > 0]                          # pas toutes identiques
    n3 = len(df)
    print(f"Répondants : {n0} -> {n1} (réponses complètes) -> {n2} (18-99 ans) "
          f"-> {n3} (réponses variées)\n")

    for t in TRAITS:
        l = LETTRE[t]
        cols = []
        for i in range(1, 11):
            v = df[f"{l}{i}"]
            cols.append(6 - v if i in INVERSES[l] else v)
        df[t] = pd.concat(cols, axis=1).mean(axis=1)
    df["sexe"] = df["gender"].map({1: "homme", 2: "femme", 3: "autre"}).fillna("non precise")
    df["tranche"] = pd.cut(df["age"], [17, 29, 59, 200], labels=["18-29", "30-59", "60+"])
    return df


def alpha_cronbach(df, l):
    cols = [(6 - df[f"{l}{i}"]) if i in INVERSES[l] else df[f"{l}{i}"] for i in range(1, 11)]
    X = pd.concat(cols, axis=1).values
    k = X.shape[1]
    return k / (k - 1) * (1 - X.var(axis=0, ddof=1).sum() / X.sum(axis=1).var(ddof=1))


def decalages(df):
    """Écart de moyenne de chaque groupe à la référence, en écarts-types (comme personas.py)."""
    z = (df[TRAITS] - df[TRAITS].mean()) / df[TRAITS].std()
    ref_age = z[df["tranche"] == "30-59"].mean()
    age = {g: (z[df["tranche"] == g].mean() - ref_age).values for g in ["18-29", "30-59", "60+"]}
    moy_hf = z[df["sexe"].isin(["homme", "femme"])].mean()
    sexe = {s: (z[df["sexe"] == s].mean() - moy_hf).values for s in ["homme", "femme"]}
    return age, sexe


def afficher_vecteurs(titre, d_base, d_projet):
    print(titre)
    print(f"  {'':8} " + " ".join(f"{LETTRE[t]:>13}" for t in TRAITS))
    for g in d_base:
        print(f"  {g:8} " + " ".join(f"{b:+6.2f} ({p:+.2f})" for b, p in zip(d_base[g], d_projet[g])))
    print("  (valeur estimée sur la base ; entre parenthèses : hypothèse actuelle du projet)\n")


def resume(df, nom):
    print(f"===== {nom} : {len(df)} personnes =====\n")
    print("Effectifs par tranche d'âge et sexe :")
    print(pd.crosstab(df["tranche"], df["sexe"], margins=True, margins_name="total").to_string(), "\n")

    print("Fiabilité des échelles (alpha de Cronbach, > 0,80 = très bon) :")
    print("  " + "  ".join(f"{LETTRE[t]} {alpha_cronbach(df, LETTRE[t]):.2f}" for t in TRAITS), "\n")

    print("Moyenne (écart-type) de chaque trait, échelle 1-5 :")
    print("  " + "  ".join(f"{LETTRE[t]} {df[t].mean():.2f} ({df[t].std():.2f})" for t in TRAITS), "\n")

    c = df[TRAITS].corr().values
    print("Corrélations entre traits : base  [hypothèse du projet]")
    print("      " + "".join(f"{LETTRE[t]:>16}" for t in TRAITS))
    for i, t in enumerate(TRAITS):
        print(f"  {LETTRE[t]:3} " + "".join(f"{c[i, j]:+8.2f} [{CORR_PROJET[i, j]:+.2f}]" for j in range(5)))
    print()

    age, sexe = decalages(df)
    afficher_vecteurs("Décalages selon l'âge (en écarts-types, référence 30-59 ans) :", age, DECALAGE_AGE_PROJET)
    afficher_vecteurs("Décalages selon le sexe (en écarts-types, référence moyenne H/F) :", sexe, DECALAGE_SEXE_PROJET)


def main():
    df = charger()

    print("Pays les plus représentés :")
    pays = df["country"].value_counts()
    print("  " + ", ".join(f"{p} {n}" for p, n in pays.head(12).items()))
    print(f"  France (FR) : {pays.get('FR', 0)} répondants\n")

    resume(df, "Base complète")
    fr = df[df["country"] == "FR"]
    if len(fr) >= 30:
        resume(fr, "France")
    else:
        print(f"France : seulement {len(fr)} répondants, trop peu pour une estimation fiable.\n")
    eu = df[df["country"].isin(["FR", "DE", "BE", "ES", "IT", "NL", "CH", "PT", "AT", "SE",
                                "DK", "NO", "FI", "IE", "PL", "GR", "CZ", "RO", "HU"])]
    resume(eu, "Europe de l'Ouest et du Nord, hors Royaume-Uni")


if __name__ == "__main__":
    main()
