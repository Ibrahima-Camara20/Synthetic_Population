"""
Population synthétique - Personnalité OCEAN tirée de vrais répondants (base BIG5)
================================================================================

On donne à chaque agent la personnalité d'un VRAI répondant de la base
Open Psychometrics « BIG5 » (questionnaire IPIP-50, ~15 600 adultes
utilisables, collectés vers 2012). C'est un appariement
statistique (« hot deck ») : chaque répondant est utilisé au plus une fois.

Règles d'appariement, dans cet ordre :
  1. Agents français <- les répondants FRANÇAIS de la base, tous utilisés :
     d'abord même tranche d'âge et même sexe ; les répondants en trop
     (surtout des 18-29 ans) vont à des agents français de 30-59 ans du même
     sexe, puis à n'importe quel agent français encore libre.
  2. Agents « étrangère UE » <- répondants d'un autre pays de l'UE
     (même âge et sexe), à défaut répondants du reste du monde.
  3. Agents « étrangère hors UE » <- répondants d'un pays hors UE
     (même âge et sexe), à défaut répondants du reste du monde.
  4. Agents français restants <- répondants de l'UE (hors France), puis du
     reste du monde (même âge et sexe).
Un agent de sexe « non precise » peut recevoir un répondant de n'importe quel sexe.

Les scores (1 à 5) sont les vrais scores du répondant (moyenne de ses 10 items,
items inversés retournés). Les z sont calculés par rapport à toute la base
nettoyée : z = 0 veut dire « dans la moyenne des répondants ».

LIMITES (à discuter dans le rapport) : répondants volontaires sur Internet,
surtout américains ; très peu de 60 ans et plus (345 dans toute la base) ;
on suppose que la personnalité ne dépend du reste du profil (revenu, logement…)
qu'à travers l'âge, le sexe et la nationalité.
"""

import os
import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
FICHIER_BIG5 = os.path.normpath(os.path.join(ICI, "..", "donnees", "ocean_big5", "BIG5", "data.csv"))
URL_BIG5 = "https://openpsychometrics.org/_rawdata/BIG5.zip"

TRAITS = ["ouverture", "conscienciosite", "extraversion", "agreabilite", "nevrosisme"]
LETTRE = {"ouverture": "O", "conscienciosite": "C", "extraversion": "E",
          "agreabilite": "A", "nevrosisme": "N"}
# Items inversés de l'IPIP-50 (clé officielle)
INVERSES = {"E": [2, 4, 6, 8, 10], "N": [2, 4], "A": [1, 3, 5, 7],
            "C": [2, 4, 6, 8], "O": [2, 4, 6]}
ITEMS = [f"{l}{i}" for l in "ENACO" for i in range(1, 11)]

# Union européenne (27 pays), codes ISO utilisés par la base
UE = {"AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE",
      "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE"}


def tranche(age):
    return "18-29" if age <= 29 else ("30-59" if age <= 59 else "60+")


def charger_base(fichier=FICHIER_BIG5):
    """Base nettoyée : adultes, réponses complètes et variées, scores et z des 5 traits."""
    if not os.path.exists(fichier):
        raise SystemExit(f"Base BIG5 introuvable : {fichier}\n"
                         f"Téléchargez {URL_BIG5} et décompressez-la dans donnees/ocean_big5/.")
    b = pd.read_csv(fichier, sep="\t")
    b = b[(b[ITEMS] > 0).all(axis=1) & (b["age"] >= 18) & (b["age"] <= 99)]
    b = b[b[ITEMS].std(axis=1) > 0].copy()
    for t in TRAITS:
        l = LETTRE[t]
        cols = [(6 - b[f"{l}{i}"]) if i in INVERSES[l] else b[f"{l}{i}"] for i in range(1, 11)]
        b[t] = pd.concat(cols, axis=1).mean(axis=1)
        b[f"z_{t}"] = (b[t] - b[t].mean()) / b[t].std()
    b["sexe"] = b["gender"].map({1: "homme", 2: "femme"}).fillna("autre")
    b["tranche"] = b["age"].apply(tranche)
    pays = b["country"].fillna("").astype(str).str.strip()
    b["origine"] = np.where(pays == "FR", "FR",
                            np.where(pays.isin(UE), "UE", "hors UE"))
    b.loc[~pays.str.fullmatch(r"[A-Z]{2}"), "origine"] = "inconnu"     # pays non renseigné
    b["donneur_id"] = b.index                                            # ligne dans data.csv
    return b.reset_index(drop=True)


def apparier(agents, base, rng):
    """
    agents : DataFrame avec les colonnes nationalite, age (tranche), sexe.
    Renvoie un tableau d'indices dans `base` (un par agent) et la source de chaque choix.
    """
    n = len(agents)
    donneur = np.full(n, -1)
    source = np.array([""] * n, dtype=object)
    libre = np.ones(len(base), dtype=bool)

    nat = agents["nationalite"].values
    age = agents["age"].values
    sexe = agents["sexe"].values

    def candidats(masque_base):
        idx = np.flatnonzero(masque_base & libre)
        return idx[rng.permutation(len(idx))]

    def remplir(agents_idx, masque_base, nom, meme_age=True, meme_sexe=True):
        """Donne un répondant libre (du masque) à chaque agent encore sans donneur.
        Sans contrainte d'âge, on prend le répondant d'âge le plus proche de la tranche."""
        for a in rng.permutation(agents_idx):
            if donneur[a] >= 0:
                continue
            m = masque_base.copy()
            if meme_age:
                m &= base["tranche"].values == age[a]
            if meme_sexe and sexe[a] in ("homme", "femme"):
                m &= base["sexe"].values == sexe[a]
            c = candidats(m)
            if len(c) and not meme_age:
                ages = base["age"].values[c]
                cible = {"18-29": 18, "30-59": 45, "60+": 99}[age[a]]
                c = c[np.argsort(np.abs(ages - cible), kind="stable")]
            if len(c):
                donneur[a], source[a] = c[0], nom
                libre[c[0]] = False

    fr_base = base["origine"].values == "FR"
    ue_base = base["origine"].values == "UE"
    hors_ue_base = base["origine"].values == "hors UE"
    tout = np.ones(len(base), dtype=bool)
    fr_ag = np.flatnonzero(nat == "francaise")

    # 1. Tous les répondants français vont à des agents français
    remplir(fr_ag, fr_base, "France (même âge et sexe)")
    for r in candidats(fr_base):                         # répondants français en trop
        s, libres_fr = base.at[r, "sexe"], fr_ag[donneur[fr_ag] < 0]
        ordre = [libres_fr[(age[libres_fr] == "30-59") & (sexe[libres_fr] == s)],
                 libres_fr[sexe[libres_fr] == s],
                 libres_fr]
        for groupe in ordre:
            if len(groupe):
                a = rng.choice(groupe)
                donneur[a], source[a] = r, "France (autre tranche d'âge)"
                libre[r] = False
                break

    # 2-3. Agents étrangers : même zone d'origine, sinon reste du monde
    ue_ag = np.flatnonzero(nat == "etrangere UE")
    remplir(ue_ag, ue_base, "UE (même âge et sexe)")
    remplir(ue_ag, tout, "monde (même âge et sexe)")
    hors_ag = np.flatnonzero(nat == "etrangere hors UE")
    remplir(hors_ag, hors_ue_base, "hors UE (même âge et sexe)")
    remplir(hors_ag, tout, "monde (même âge et sexe)")

    # 4. Agents français restants : UE d'abord, puis reste du monde
    remplir(fr_ag, ue_base, "UE (même âge et sexe)")
    remplir(fr_ag, tout, "monde (même âge et sexe)")

    # Pas assez de répondants (surtout les hommes de 60 ans et plus) : même sexe et âge
    # le plus proche, car la personnalité varie plus avec le sexe qu'entre 57 et 62 ans.
    tous = np.arange(n)
    remplir(tous, tout, "monde (même sexe, âge le plus proche)", meme_age=False)
    remplir(tous, tout, "monde (âge et sexe différents)", meme_age=False, meme_sexe=False)
    assert (donneur >= 0).all(), "Pas assez de répondants dans la base"
    return donneur, source


def ocean_depuis_base(df, rng, fichier=FICHIER_BIG5):
    """Ajoute à df (population décodée) les colonnes des 5 traits, leurs z et le donneur."""
    base = charger_base(fichier)
    donneur, source = apparier(df, base, rng)
    d = base.iloc[donneur].reset_index(drop=True)
    for t in TRAITS:
        df[f"z_{t}"] = d[f"z_{t}"].round(2).values
        df[t] = d[t].round(2).values
    df["ocean_donneur"] = d["donneur_id"].values
    df["ocean_pays"] = d["country"].fillna("?").values
    df["ocean_age"] = d["age"].values
    df["ocean_sexe"] = d["sexe"].values
    df["ocean_source"] = source
    return df


def bilan(df):
    """Résumé de l'appariement (pour vérifier et pour le rapport)."""
    print("Origine des personnalités (base BIG5) :")
    print(pd.crosstab([df["nationalite"], df["ocean_source"]], df["age"], margins=True,
                      margins_name="total").to_string())
    ecart = (df["ocean_age"] - df["age_annees"]).abs() if "age_annees" in df else None
    if ecart is not None:
        print(f"\nÉcart d'âge agent / répondant : médiane {ecart.median():.0f} ans, "
              f"max {ecart.max():.0f} ans")
    print(f"Répondants français utilisés : {(df['ocean_pays'] == 'FR').sum()}")
