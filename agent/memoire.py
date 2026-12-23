"""
Labo des agents - Ce que les agents savent les uns des autres
=============================================================

Niveau 0 (condition témoin) : un agent ne connaît de ses voisins que le nom et l'âge.

Niveau 1 (par défaut), « l'observable » : ce que tout voisin d'immeuble finit par savoir, tiré
de la fiche mais FILTRÉ :
  - donné tel quel : logement (pièces, étage), propriétaire ou locataire, depuis
    quand il habite là, foyer (seul, en couple, parent isolé), occupation (métier,
    étudiant, retraité, sans emploi), résidence secondaire, tabac, problème de santé
    visible, engagement militant ou syndical ;
  - donné sous forme d'IMPRESSION : le niveau de vie (« semble à l'aise »,
    « semble compter ses dépenses »), jamais le revenu en euros. Avec
    FIABILITE_IMPRESSION < 1, l'impression peut être fausse (décalée d'un cran) ;
  - jamais donné : le revenu exact, la marge secrète (plafond), la personnalité,
    la nationalité (seul le nom la suggère, comme dans la réalité).

L'impression qu'un agent A a d'un voisin B est tirée avec une graine fixée par
(A, B) : A garde la même impression de B d'une scène à l'autre.

Remarque : la population n'a pas d'attribut « voiture » ; on n'invente rien qui ne
soit dans la fiche.

Niveau 2, « le vécu » : les SOUVENIRS des assemblées précédentes (voir campagne.py).
Après chaque scène d'une campagne, chaque agent garde :
  - un souvenir FACTUEL, écrit par le programme à partir du résultat (toujours juste) :
    accord ou non, ce qui a été voté, ce que ça lui coûte, qui a cédé ;
  - avec la mémoire « complète », un souvenir SUBJECTIF : 2 ou 3 phrases écrites par
    l'agent lui-même, à la première personne et avec son caractère (ce qu'il a pensé
    de ses voisins, ce qu'il a appris sur eux).
Les souvenirs sont rangés dans scenes/memoires.jsonl, par CAMPAGNE (une campagne =
un groupe qui enchaîne des AG dans une condition d'expérience : les souvenirs d'une
condition ne fuient jamais dans une autre). Avant une scène, chaque agent se rappelle
ses souvenirs les plus récents qui concernent au moins un des voisins présents.
"""

import json
import os
import re
import threading
from datetime import datetime

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
CHEMIN = os.path.join(ICI, "scenes", "memoires.jsonl")
_VERROU = threading.Lock()
MODES_MEMOIRE = ("aucune", "factuelle", "complete")
SOUVENIRS_MAX = 3                   # souvenirs rappelés par scène (petits modèles : consigne courte)

FIABILITE_IMPRESSION = 1.0          # probabilité que l'impression de niveau de vie soit juste
NIVEAUX = ["modeste", "moyen", "aise"]

IMPRESSIONS = {
    "modeste": "semble avoir des moyens modestes et compter ses dépenses",
    "moyen": "semble avoir des revenus moyens, sans plus",
    "aise": "semble à l'aise financièrement",
}


def _e(p, masc, fem):
    return fem if p.get("sexe_fiche") == "femme" else masc


def impression(observateur, voisin, fiabilite=FIABILITE_IMPRESSION):
    """Niveau de vie perçu (modeste, moyen, aise) de `voisin` par `observateur`."""
    vrai = voisin["revenu"]
    if fiabilite >= 1:
        return vrai
    rng = np.random.default_rng([int(observateur["id"]), int(voisin["id"]), 7])
    if rng.random() < fiabilite:
        return vrai
    k = NIVEAUX.index(vrai)
    voisins = [n for n in (k - 1, k + 1) if 0 <= n < len(NIVEAUX)]
    return NIVEAUX[voisins[int(rng.integers(len(voisins)))]]


def observable(voisin, observateur=None, fiabilite=FIABILITE_IMPRESSION):
    """Ce que l'on sait d'un voisin en vivant dans le même immeuble (texte d'une ligne)."""
    p = voisin
    il = _e(p, "il", "elle")
    morceaux = []

    # Occupation et foyer
    situation = str(p["situation"])
    if situation.startswith(("étudiant", "retraité", "sans emploi")):
        morceaux.append(situation)
    else:
        morceaux.append(f"travaille comme {situation}")
    foyer = {"seul": f"vit {_e(p, 'seul', 'seule')}", "en couple": "vit en couple",
             "famille monoparentale": f"élève seul{_e(p, '', 'e')} son enfant"}[p["foyer"]]
    if str(p.get("foyer_txt")) in ("veuf", "veuve"):
        foyer = p["foyer_txt"]
    morceaux.append(foyer)

    # Logement
    etage = {0: "au rez-de-chaussée", 1: "au 1er"}.get(int(p["etage"]), f"au {int(p['etage'])}e")
    pieces = f"{int(p['pieces'])} pièce" + ("s" if int(p["pieces"]) > 1 else "")
    statut = {"proprietaire": "propriétaire", "locataire": "locataire",
              "loge gratuitement": f"{_e(p, 'logé', 'logée')} gratuitement"}[p["logement"]]
    morceaux.append(f"{statut} d'un {pieces} {etage}, dans l'immeuble depuis {int(p['annee_achat'])}")

    # Niveau de vie : une impression, pas un montant
    niveau = impression(observateur, p, fiabilite) if observateur is not None else p["revenu"]
    morceaux.append(IMPRESSIONS[niveau])

    # Ce qui se voit
    if p.get("residence_secondaire") == "oui":
        morceaux.append("part souvent dans sa résidence secondaire")
    if p.get("tabac") == "fumeur":
        morceaux.append("fume sur son balcon")
    elif p.get("tabac") == "vapoteur":
        morceaux.append("vapote")
    if p.get("sante") == "handicap lourd":
        morceaux.append("vit avec un handicap lourd")
    elif p.get("sante") == "probleme de sante limitant":
        morceaux.append("se déplace difficilement")
    if p.get("engagement") == "militant associatif ou politique":
        morceaux.append(f"est {_e(p, 'engagé', 'engagée')} dans une association ou un parti")
    elif p.get("engagement") == "syndique":
        morceaux.append(f"est {_e(p, 'syndiqué', 'syndiquée')}")

    return f"{p['prenom']} {p['nom']}, {int(p['age_annees'])} ans : " + ", ".join(morceaux) + "."


def bloc_voisins(observateur, voisins, niveau=1, fiabilite=FIABILITE_IMPRESSION):
    """Bloc à insérer dans la consigne d'un agent ; chaîne vide au niveau 0."""
    if not niveau:
        return ""
    lignes = "\n".join(f"- {observable(v, observateur, fiabilite)}" for v in voisins)
    return ("\nCE QUE TU SAIS DE TES VOISINS (ce que tout le monde voit dans l'immeuble ; le niveau de vie "
            "n'est qu'une impression)\n" + lignes +
            "\nTu peux t'en servir comme dans la vraie vie, avec tact ou non selon ton caractère, "
            "mais ne récite pas cette liste.\n")


# ---------------------------------------------------------------------------
# Niveau 2 : les souvenirs
# ---------------------------------------------------------------------------
def _nom(p):
    return f"{p['prenom']} {p['nom']}"


def _attitude(c, toi=False):
    """Concession d'un agent (dict de negociation.concessions) -> mots ; toi : à la 2e personne."""
    a = "as" if toi else "a"
    if not c or c.get("concession_eur") is None:
        return f"n'{a} pas fait de proposition chiffrée"
    part = c.get("concession_part") or 0
    if part >= 0.2:
        return f"{a} beaucoup cédé"
    if part > 0:
        return f"{a} un peu cédé"
    return f"n'{a} pas bougé de ta position" if toi else "n'a pas bougé de sa position"


def souvenir_factuel(res, k, numero_ag=None):
    """Souvenir de l'agent n° k d'une scène (résultat de adaptateur.lancer_scene), écrit par le
    programme : ne contient que des faits vérifiés."""
    noms = res["noms"]
    moi = noms[k]
    autres = [n for n in noms if n != moi]
    titre = ((res.get("config") or {}).get("scenario") or {}).get("titre", "les travaux")
    quand = f"À l'assemblée n° {numero_ag}" if numero_ag else "À une assemblée précédente"
    t = f"{quand} ({titre}), avec {' et '.join(autres)} : "
    if res.get("accord"):
        hausse = (res.get("hausses") or [None] * len(noms))[k]
        t += f"accord sur {res.get('proposition_finale')}"
        t += f", soit {hausse} € de plus par mois pour toi. " if hausse is not None else ". "
    else:
        t += "aucun accord. "
        if res.get("offre_syndic_refusee"):
            t += "La proposition du syndic a été refusée. "
    conc = {c["nom"]: c for c in (res.get("concessions") or []) if isinstance(c, dict)}
    t += " ; ".join([f"Toi, tu {_attitude(conc.get(moi), True)}"] +
                    [f"{n} {_attitude(conc.get(n))}" for n in autres]) + "."
    return t


def consigne_souvenir(p, autres):
    from personas import texte_fiche                       # import local : évite un cycle
    return (f"Tu es {_nom(p)}. Voici ta fiche (pour toi seul) :\n{texte_fiche(p)}\n\n"
            "Tu viens de sortir d'une discussion avec tes voisins avant l'assemblée générale de la "
            "copropriété. Écris ce que tu en retiens, pour t'en souvenir l'an prochain : 2 ou 3 phrases, "
            "60 mots au plus, à la première personne, avec ton caractère. Dis ce que tu penses de "
            f"{' et de '.join(_nom(a) for a in autres)} (leur attitude, ce que tu as appris sur leur "
            "situation, si tu leur fais confiance). N'invente aucun montant. Écris seulement le souvenir.")


def souvenir_subjectif(client, p, autres, dialogue, factuel):
    """Le souvenir écrit par l'agent lui-même (un appel au modèle)."""
    if client.backend == "test":
        return f"Je me souviens de {' et de '.join(_nom(a) for a in autres)} : une discussion difficile."
    scene = "\n".join(f"{n} : {t}" for n, t, *_ in dialogue)
    brut = client.repondre(consigne_souvenir(p, autres),
                           [{"role": "user", "content": f"LA DISCUSSION\n{scene}\n\nCE QUI A ÉTÉ DÉCIDÉ\n{factuel}"}])
    brut = re.sub(r"<think>.*?(</think>|$)", "", brut, flags=re.S).strip().strip('"«» ')
    mots = brut.split()
    return " ".join(mots[:80]) + ("…" if len(mots) > 80 else "")


def montants_inventes(subjectif, factuel):
    """Montants en euros du souvenir subjectif absents du souvenir factuel (à 2 % près) :
    l'agent a « arrangé » ses souvenirs. Les petits modèles le font malgré la consigne."""
    if not subjectif:
        return []
    from juge import montants
    vrais = montants(factuel)
    return [x for x in montants(subjectif) if x >= 5 and not any(abs(x - v) <= max(1.0, 0.02 * v) for v in vrais)]


def enregistrer(campagne, numero_ag, scene_id, p, voisins, factuel, subjectif=None):
    os.makedirs(os.path.dirname(CHEMIN), exist_ok=True)
    ligne = {"campagne": campagne, "ag": numero_ag, "scene_id": scene_id,
             "date": datetime.now().isoformat(timespec="seconds"),
             "agent": int(p["id"]), "voisins": [int(v["id"]) for v in voisins],
             "factuel": factuel, "subjectif": subjectif,
             "montants_inventes": montants_inventes(subjectif, factuel)}
    with _VERROU, open(CHEMIN, "a", encoding="utf-8") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
    return ligne


def lire(campagne=None):
    if not os.path.exists(CHEMIN):
        return []
    out = []
    with _VERROU, open(CHEMIN, encoding="utf-8") as f:
        for l in f:
            try:
                d = json.loads(l)
            except json.JSONDecodeError:
                continue
            if campagne is None or d.get("campagne") == campagne:
                out.append(d)
    return out


def rappeler(campagne, p, presents, maximum=SOUVENIRS_MAX):
    """Souvenirs de l'agent p dans cette campagne qui concernent au moins un voisin présent,
    du plus ancien au plus récent (les `maximum` plus récents)."""
    ids = {int(v["id"]) for v in presents}
    miens = [d for d in lire(campagne) if d["agent"] == int(p["id"]) and ids & set(d["voisins"])]
    miens.sort(key=lambda d: (d.get("ag") or 0, d["date"]))
    return miens[-maximum:]


def bloc_souvenirs(souvenirs, mode="factuelle"):
    """Bloc à insérer dans la consigne ; chaîne vide sans mémoire ou sans souvenir."""
    if mode == "aucune" or not souvenirs:
        return ""
    lignes = []
    for d in souvenirs:
        lignes.append(f"- {d['factuel']}")
        if mode == "complete" and d.get("subjectif"):
            lignes.append(f"  Ce que tu en avais retenu : « {d['subjectif']} »")
    return ("\nCE DONT TU TE SOUVIENS (les discussions des années précédentes avec ces voisins)\n"
            + "\n".join(lignes) +
            "\nCes souvenirs peuvent influencer ta façon de les traiter, comme dans la vraie vie ; "
            "ne les récite pas.\n")
