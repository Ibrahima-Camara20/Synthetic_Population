"""
Faisabilité financière d'une rénovation énergétique en copropriété
==================================================================

Répond à une question de politique publique, sans aucun modèle de langage :

    Pour quelle part des copropriétés existe-t-il un plan de financement
    acceptable, et comment cette part varie-t-elle avec le niveau d'aide ?

Deux seuils très différents sont mesurés :

  - MAJORITÉ  : les copropriétaires qui peuvent payer détiennent plus de la
                moitié des tantièmes (condition de l'article 25, approchée).
  - UNANIMITÉ : *tous* peuvent payer, donc personne ne se voit imposer une
                dépense qu'il n'a pas les moyens d'assumer.

L'écart entre les deux est le résultat : la règle de majorité permet à une
majorité d'engager une minorité insolvable.

Paramètres par défaut : plafond MaPrimeRénov' Copropriété (25 000 € de travaux
par logement), aides de 30 % (gain énergétique 35 %) et 45 % (gain 50 %).

    python etudes/faisabilite.py
    python etudes/faisabilite.py --lots 12 --seuil 0.07 --csv resultats/faisabilite.csv

Hypothèses, à citer avec les résultats :
  - les intérêts du prêt collectif sont ignorés (optimiste) ;
  - les immeubles sont tirés au hasard dans la population, alors que les
    copropriétés réelles sont socialement plus homogènes : l'hétérogénéité
    intra-immeuble est donc surestimée, et l'écart majorité / unanimité aussi ;
  - un ménage accepte une hausse de charges jusqu'à --seuil de son revenu.
"""

import argparse
import csv
import os
import random
import statistics

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
POPULATION = os.path.join(RACINE, "agent", "population_agents.csv")

# Critère d'éligibilité : on ne vote des travaux de copropriété qu'en étant propriétaire.
ELIGIBLE = lambda r: r["logement"] == "proprietaire" and r["zone"] == "ville"


def charger(chemin):
    with open(chemin, encoding="utf-8") as f:
        lots = [(float(r["tantiemes"]), float(r["revenu_mensuel"]))
                for r in csv.DictReader(f) if ELIGIBLE(r)]
    if len(lots) < 2:
        raise SystemExit(f"Pas assez de copropriétaires éligibles dans {chemin}.")
    return lots


def immeuble(lots, nb, rng):
    """Tire nb copropriétaires et renormalise leurs tantièmes à 1000 pour cet immeuble."""
    tires = rng.sample(lots, nb)
    total = sum(t for t, _ in tires)
    return [(1000 * t / total, revenu) for t, revenu in tires]


def etudier(lots, aide, nb_lots, cout_par_lot, seuil, annees_max, tirages, graine):
    """Part des immeubles où un plan de financement passe, à ce niveau d'aide."""
    rng = random.Random(graine)
    reste_total = cout_par_lot * nb_lots * (1 - aide)
    majorite = unanimite = 0
    charges = []
    for _ in range(tirages):
        copro = immeuble(lots, nb_lots, rng)
        parts = [(reste_total * t / 1000, revenu, t) for t, revenu in copro]
        charges += [p for p, _, _ in parts]
        passe_maj = passe_una = False
        for annees in range(1, annees_max + 1):
            peut = [(p / (12 * annees)) <= seuil * revenu for p, revenu, _ in parts]
            poids = sum(t for (_, _, t), ok in zip(parts, peut) if ok)
            passe_maj |= poids > 500                       # plus de la moitié des tantièmes
            passe_una |= all(peut)
        majorite += passe_maj
        unanimite += passe_una
    return {"aide": aide,
            "majorite": 100 * majorite / tirages,
            "unanimite": 100 * unanimite / tirages,
            "reste_median": statistics.median(charges)}


def main():
    a = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--population", default=POPULATION)
    a.add_argument("--lots", type=int, default=10, help="logements par copropriété")
    a.add_argument("--cout", type=float, default=25000,
                   help="coût des travaux par logement (défaut : plafond MaPrimeRénov')")
    a.add_argument("--seuil", type=float, default=0.05,
                   help="hausse mensuelle acceptable, en part du revenu")
    a.add_argument("--annees", type=int, default=15, help="durée maximale du prêt collectif")
    a.add_argument("--tirages", type=int, default=3000, help="nombre d'immeubles simulés")
    a.add_argument("--graine", type=int, default=12)
    a.add_argument("--pas", type=float, default=0.05, help="pas de la courbe d'aide")
    a.add_argument("--aide-max", type=float, default=0.60)
    a.add_argument("--csv", default=None, help="écrire la courbe complète dans ce fichier")
    o = a.parse_args()

    lots = charger(o.population)
    niveaux = [round(k * o.pas, 4) for k in range(int(o.aide_max / o.pas) + 1)]
    courbe = [etudier(lots, aide, o.lots, o.cout, o.seuil, o.annees, o.tirages, o.graine)
              for aide in niveaux]

    print(f"Copropriétaires éligibles : {len(lots)}")
    print(f"{o.tirages} immeubles de {o.lots} lots, {o.cout:,.0f} € de travaux par logement, "
          f"prêt jusqu'à {o.annees} ans".replace(",", " "))
    print(f"Un ménage accepte une hausse jusqu'à {o.seuil:.0%} de son revenu mensuel.\n")
    print(f"{'aide':>6}{'majorité art. 25':>19}{'tous peuvent payer':>21}{'reste à charge médian':>24}")
    for r in courbe:
        print(f"{r['aide']:>5.0%}{r['majorite']:>17.0f} %{r['unanimite']:>19.0f} %"
              f"{r['reste_median']:>20,.0f} €".replace(",", " "))

    repere = {r["aide"]: r for r in courbe}
    if 0.0 in repere and 0.3 in repere:
        z, t = repere[0.0], repere[0.3]
        print(f"\nSans aide : une majorité peut financer dans {z['majorite']:.0f} % des immeubles, "
              f"mais tout le monde ne le peut que dans {z['unanimite']:.0f} %.")
        print(f"Avec 30 % d'aide, cette seconde part passe à {t['unanimite']:.0f} %. "
              f"L'aide ne débloque pas la majorité — elle permet à la minorité de suivre.")

    if o.csv:
        os.makedirs(os.path.dirname(os.path.abspath(o.csv)), exist_ok=True)
        with open(o.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(courbe[0]))
            w.writeheader()
            w.writerows(courbe)
        print(f"\nCourbe écrite dans {o.csv}")


if __name__ == "__main__":
    main()