"""
Labo des agents - Le portrait de personnalité donné à un agent
==============================================================

Trois façons de décrire la personnalité d'un agent dans sa fiche (réglage « portrait ») :

  marques  (défaut, historique) : seulement les 1 à 3 traits marqués (|z| >= 0,6), une
           phrase de comportement chacun (personas.traits_marques). Les autres traits ne
           sont pas décrits : le juge ne les perçoit pas (voir perception.py).
  gradue   : les CINQ traits, chacun avec son niveau (très bas, bas, moyen, haut, très
           haut, selon le z) et le comportement qui va avec, en situation de discussion.
  items    : le portrait gradué, plus les VRAIES réponses du répondant BIG5 aux questions
           qui le caractérisent le plus (2 par trait : celles qui vont le plus dans le sens
           de son niveau, ou les plus tranchées si le trait est moyen), traduites en français. Transmet la nuance propre à la personne :
           deux agents « très agréables » n'ont pas répondu aux mêmes questions.
           Sans répondant (anciennes personnalités « tirage »), on retombe sur « gradue ».

Les questions sont celles de l'IPIP-50 (domaine public), traduites ici.
"""

import os
from functools import lru_cache

PORTRAITS = ("marques", "gradue", "items")
TRAITS = ["ouverture", "conscienciosite", "extraversion", "agreabilite", "nevrosisme"]
NOMS_TRAITS = {"ouverture": "ouverture d'esprit", "conscienciosite": "rigueur",
               "extraversion": "extraversion", "agreabilite": "amabilité",
               "nevrosisme": "anxiété, émotivité"}
NIVEAUX = ["très bas", "bas", "moyen", "haut", "très haut"]


def niveau(z):
    """z -> rang 0 (très bas) à 4 (très haut)."""
    z = float(z)
    return 0 if z <= -1.0 else 1 if z <= -0.4 else 2 if z < 0.4 else 3 if z < 1.0 else 4


DESCRIPTIONS = {
    "ouverture": [
        "se méfie franchement des nouveautés, veut s'en tenir à ce qui a toujours marché",
        "préfère le concret et les solutions éprouvées aux idées nouvelles",
        "ni attaché à l'habitude, ni attiré par la nouveauté",
        "curieux, prêt à envisager d'autres façons de faire",
        "plein d'idées, propose volontiers des solutions originales",
    ],
    "conscienciosite": [
        "désinvolte, ne vérifie rien, décide à l'instinct",
        "peu soucieux des détails, approximatif sur les chiffres",
        "raisonnablement sérieux, sans être pointilleux",
        "organisé et précis, vérifie les chiffres",
        "très rigoureux, pointilleux sur les chiffres, les règles et les délais",
    ],
    "extraversion": [
        "très réservé : parle peu, répond brièvement, n'impose jamais le sujet",
        "plutôt discret, laisse les autres parler en premier",
        "parle quand il faut, sans chercher à mener la discussion",
        "à l'aise, prend volontiers la parole et cherche à convaincre",
        "très expansif : parle beaucoup, avec aplomb, mène la discussion",
    ],
    "agreabilite": [
        "dur et méfiant : tient tête, parle sans ménagement, peut être blessant",
        "plutôt direct et critique, défend d'abord ses intérêts",
        "courtois sans être particulièrement conciliant",
        "chaleureux, attentif aux autres, cherche le compromis",
        "très conciliant : évite le conflit, cède facilement pour faire plaisir",
    ],
    "nevrosisme": [
        "imperturbable : reste calme quoi qu'il arrive",
        "plutôt serein face aux difficultés",
        "s'inquiète parfois, sans excès",
        "s'inquiète vite et s'agace facilement",
        "très anxieux et à fleur de peau : dramatise, se vexe et s'emporte vite",
    ],
}

# IPIP-50 (clé : lettre du trait + numéro), traduit en français à la première personne
ITEMS_FR = {
    "E1": "Je suis le boute-en-train des soirées.", "E2": "Je ne parle pas beaucoup.",
    "E3": "Je me sens à l'aise avec les gens.", "E4": "Je reste en retrait.",
    "E5": "C'est moi qui engage la conversation.", "E6": "J'ai peu de choses à dire.",
    "E7": "En soirée, je parle à beaucoup de gens différents.",
    "E8": "Je n'aime pas attirer l'attention sur moi.",
    "E9": "Être le centre de l'attention ne me dérange pas.", "E10": "Je suis silencieux avec les inconnus.",
    "N1": "Je stresse facilement.", "N2": "Je suis détendu la plupart du temps.",
    "N3": "Je me fais du souci pour tout.", "N4": "J'ai rarement le cafard.",
    "N5": "Je suis facilement perturbé.", "N6": "Je me mets facilement dans tous mes états.",
    "N7": "Je change souvent d'humeur.", "N8": "J'ai de fréquentes sautes d'humeur.",
    "N9": "Je m'énerve facilement.", "N10": "J'ai souvent le cafard.",
    "A1": "Les autres ne me préoccupent pas beaucoup.", "A2": "Les gens m'intéressent.",
    "A3": "Il m'arrive d'insulter les gens.", "A4": "Je comprends ce que ressentent les autres.",
    "A5": "Les problèmes des autres ne m'intéressent pas.", "A6": "J'ai le cœur tendre.",
    "A7": "Les autres ne m'intéressent pas vraiment.", "A8": "Je prends du temps pour les autres.",
    "A9": "Je ressens les émotions des autres.", "A10": "Je mets les gens à l'aise.",
    "C1": "Je suis toujours préparé.", "C2": "Je laisse traîner mes affaires.",
    "C3": "Je fais attention aux détails.", "C4": "Je mets la pagaille partout.",
    "C5": "Je fais les corvées tout de suite.", "C6": "J'oublie souvent de ranger les choses à leur place.",
    "C7": "J'aime l'ordre.", "C8": "Je me dérobe à mes obligations.",
    "C9": "Je suis un emploi du temps.", "C10": "Je suis exigeant dans mon travail.",
    "O1": "J'ai un vocabulaire riche.", "O2": "J'ai du mal à comprendre les idées abstraites.",
    "O3": "J'ai une imagination débordante.", "O4": "Les idées abstraites ne m'intéressent pas.",
    "O5": "J'ai d'excellentes idées.", "O6": "Je n'ai pas beaucoup d'imagination.",
    "O7": "Je comprends vite.", "O8": "J'emploie des mots compliqués.",
    "O9": "Je passe du temps à réfléchir.", "O10": "Je déborde d'idées.",
}
LETTRE = {"ouverture": "O", "conscienciosite": "C", "extraversion": "E", "agreabilite": "A", "nevrosisme": "N"}
REPONSES = {1: "pas du tout vrai pour toi", 2: "plutôt faux pour toi", 4: "plutôt vrai pour toi",
            5: "tout à fait vrai pour toi"}


@lru_cache(maxsize=1)
def _base_brute():
    import pandas as pd
    import ocean_big5
    if not os.path.exists(ocean_big5.FICHIER_BIG5):
        return None
    return pd.read_csv(ocean_big5.FICHIER_BIG5, sep="\t", usecols=list(ITEMS_FR))


def reponses(p):
    """Les 50 réponses (1 à 5) du répondant BIG5 de l'agent, ou None."""
    d = p.get("ocean_donneur") if hasattr(p, "get") else None
    try:
        d = int(d)
    except (TypeError, ValueError):
        return None
    b = _base_brute()
    if b is None or d not in b.index:
        return None
    return {k: int(v) for k, v in b.loc[d].items()}


def items_caracteristiques(p, par_trait=2):
    """[(trait, texte de la question, réponse)] : 2 questions par trait.
    Trait nettement haut ou bas (|z| >= 0,4) : les réponses qui vont le plus dans le sens du
    trait (une vraie personne a des réponses contradictoires, qui dérouteraient le modèle).
    Trait moyen : les réponses les plus éloignées de « neutre ». Jamais de réponse neutre (3)."""
    from ocean_big5 import INVERSES
    rep = reponses(p)
    if not rep:
        return []
    out = []
    for t in TRAITS:
        l, z = LETTRE[t], float(p[f"z_{t}"])
        sens = 0 if abs(z) < 0.4 else (1 if z > 0 else -1)

        def poids(i):
            r = rep[f"{l}{i}"]
            cle = 6 - r if i in INVERSES[l] else r                   # score dans le sens du trait
            return (cle - 3) * sens if sens else abs(r - 3)
        nums = [i for i in range(1, 11) if rep.get(f"{l}{i}", 3) != 3 and poids(i) > 0]
        nums.sort(key=lambda i: -poids(i))                             # tri stable : ordre du questionnaire
        out += [(t, ITEMS_FR[f"{l}{i}"], rep[f"{l}{i}"]) for i in nums[:par_trait]]
    return out


def texte(p, mode="gradue"):
    """Lignes « Personnalité » de la fiche pour les portraits gradue et items."""
    lignes = ["Personnalité (chaque trait, de très bas à très haut) :"]
    for t in TRAITS:
        k = niveau(p[f"z_{t}"])
        lignes.append(f"- {NOMS_TRAITS[t]} : {NIVEAUX[k]} ({DESCRIPTIONS[t][k]})")
    if mode == "items":
        its = items_caracteristiques(p)
        if its:
            lignes.append("Tes réponses à un questionnaire de personnalité (elles disent comment tu es) :")
            lignes += [f"- « {q} » : {REPONSES[r]}" for _, q, r in its]
    return "\n".join(lignes)
