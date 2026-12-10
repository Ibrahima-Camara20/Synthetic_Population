"""
Labo des agents - Campagnes d'assemblées successives (mémoire des agents)
=========================================================================

Une CAMPAGNE : un même groupe de copropriétaires se retrouve à plusieurs assemblées
générales (AG) successives. Le projet de travaux n'est souvent pas voté du premier
coup : il revient à l'ordre du jour l'année suivante, avec une nouvelle urgence et
parfois un budget révisé (SUITE_AG).

Une EXPÉRIENCE compare des conditions sur les MÊMES groupes et la MÊME suite d'AG :
  memoire       aucune     : chaque AG part de zéro (témoin) ;
                factuelle  : chaque agent se rappelle ce qui a été décidé et qui a cédé ;
                complete   : + le souvenir qu'il a écrit lui-même, avec son caractère ;
  connaissance  0 / 1      : les agents savent ou non ce que tout voisin observe des autres.
Chaque (groupe, condition) est une campagne à part : ses souvenirs ne servent qu'à elle.

Toutes les scènes vont dans le journal comme une expérience du labo
(variante = condition, unite = « groupe-agN ») : l'onglet Expériences les compare
paire par paire (McNemar) ; les souvenirs sont dans scenes/memoires.jsonl.

Exemples :
    python campagne.py --backend test --groupes 2
    python campagne.py --backend ollama --modele qwen3.5:4b --groupes 5 --ag 3 \
        --memoire aucune,factuelle,complete --connaissance 0

Reprendre une campagne interrompue (mêmes arguments, plus l'identifiant affiché au départ) :
    python campagne.py ... --reprendre c1a2b3
Les AG déjà jouées sans erreur sont sautées ; les souvenirs déjà écrits restent valables.
"""

import argparse
import copy
import itertools
import uuid

import numpy as np

import adaptateur as ad
import journal
import memoire as mem
import scene

# Ce qui change d'une AG à l'autre (le reste du scénario est celui de scene.SCENARIO)
SUITE_AG = [
    {},
    {"titre": "Le projet de rénovation revient à l'ordre du jour",
     "lieu": "la cour de l'immeuble, un samedi matin, un an après la dernière assemblée",
     "urgent": "les infiltrations dans la cage d'escalier"},
    {"titre": "Le projet de rénovation, troisième fois",
     "lieu": "le local à vélos, deux ans après la première assemblée, juste avant la nouvelle",
     "urgent": "la mise aux normes de l'électricité des parties communes",
     "budget_annuel": 33000,
     "projet": "rénover le hall (éclairage, carrelage, boîtes aux lettres), remplacer "
               "l'ascenseur et installer un visiophone, pour 33 000 € de plus par an (devis révisés)"},
]


def config_ag(numero, base=None):
    """Configuration de l'AG n° numero (à partir de 1)."""
    base = copy.deepcopy(base or ad.config_defaut())
    if numero > len(SUITE_AG):
        raise ValueError(f"La suite ne compte que {len(SUITE_AG)} AG (voir SUITE_AG).")
    base["scenario"] = {**base["scenario"], **SUITE_AG[numero - 1]}
    return ad.normaliser_config(base)


def conditions(memoires, connaissances):
    return [{"nom": f"mémoire {m}" + (", voisins connus" if c else ""), "memoire": m, "connaissance": bool(c)}
            for c, m in itertools.product(connaissances, memoires)]


def deja_jouees(exp, groupes):
    """(variante, unite) des AG de l'expérience exp déjà au journal sans erreur. Vérifie que les
    groupes sont bien ceux de l'expérience (mêmes arguments de tirage qu'au départ)."""
    faites = set()
    for l in journal.lire():
        if l.get("experience") != exp:
            continue
        g = int(str(l.get("unite", "0-")).split("-")[0])
        if not 1 <= g <= len(groupes) or sorted(l["ids"]) != sorted(groupes[g - 1]):
            raise ValueError(f"Le groupe {g} de l'expérience {exp} ne correspond pas : relancez avec les "
                             "mêmes arguments (--groupes, --ids, --graine, --tirage, --taille) qu'au départ.")
        if not l.get("erreur"):
            faites.add((l.get("variante"), l.get("unite")))
    return faites


def lancer(groupes, conds, nb_ag=3, reglages=None, nom="", graine=0, tirage="opposes_zone",
           afficher=print, reprendre=None):
    """Joue l'expérience ; renvoie son identifiant. reglages : arguments de ad.lancer_scene
    (backend, modele, tours…). reprendre : identifiant d'une expérience interrompue à compléter."""
    reglages = dict(reglages or {})
    df = ad.charger_population()
    exp = reprendre or "c" + uuid.uuid4().hex[:5]
    faites = deja_jouees(exp, groupes) if reprendre else set()
    if reprendre:
        afficher(f"Reprise de {exp} : {len(faites)} AG déjà jouée(s), sautée(s).")
    else:
        afficher(f"Expérience {exp} (pour la reprendre si elle s'interrompt : --reprendre {exp})")
    rng = np.random.default_rng(graine)
    total, fait = len(groupes) * len(conds) * nb_ag, 0
    for g, ids in enumerate(groupes, 1):
        agents = [ad.agent(df, i) for i in ids]
        for j in rng.permutation(len(conds)):                 # ordre des conditions tiré au hasard
            c = conds[j]
            campagne = f"{exp}-g{g}-{c['memoire']}-{int(c['connaissance'])}"
            for n in range(1, nb_ag + 1):
                if (c["nom"], f"{g}-ag{n}") in faites:
                    fait += 1
                    continue
                cfg = config_ag(n)
                r = ad.lancer_scene(agents, config=cfg, memoire=c["memoire"], connaissance=c["connaissance"],
                                    campagne=campagne, numero_ag=n,
                                    **{k: v for k, v in reglages.items() if k != "etiquette"})
                ligne = journal.ajouter(r, serie=exp, etiquette=reglages.get("etiquette", ""),
                                        experience=exp, experience_nom=nom or f"Campagne {exp}",
                                        variante=c["nom"], variante_rang=j, unite=f"{g}-ag{n}",
                                        mode_agents=tirage,
                                        reglages_variante={"reglages": {k: v for k, v in reglages.items()
                                                                        if k in ("backend", "modele", "temperature", "tours", "portrait", "rappels", "syndic")}
                                                           | {"memoire": c["memoire"], "connaissance": c["connaissance"]},
                                                           "marges": cfg["marges"]})
                ad.memoriser(r, agents, ligne["scene_id"], reglages.get("backend", "test"), reglages.get("modele"),
                             reglages.get("base_url"), reglages.get("sans_reflexion", True))
                fait += 1
                etat = r["erreur"] or ("accord" if r["accord"] else "pas d'accord")
                rappel = sum(len(v) for v in (r.get("souvenirs_rappeles") or {}).values())
                afficher(f"[{fait}/{total}] groupe {g} · {c['nom']} · AG {n} : {etat}"
                         f" ({rappel} souvenir(s) rappelé(s), {r['duree_s']} s)")
    return exp


def main():
    ap = argparse.ArgumentParser(description="Assemblées successives : effet de la mémoire des agents.")
    ap.add_argument("--backend", default="test", choices=["test", "ollama", "openai", "anthropic"])
    ap.add_argument("--modele")
    ap.add_argument("--base-url")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--tours", type=int, default=30)
    ap.add_argument("--sans-reflexion", action="store_true", default=True)
    ap.add_argument("--groupes", type=int, default=5, help="nombre de groupes tirés")
    ap.add_argument("--ids", help="un groupe imposé, ex. 12,345")
    ap.add_argument("--taille", type=int, default=2, choices=[2, 3])
    ap.add_argument("--ag", type=int, default=len(SUITE_AG), help="nombre d'AG par campagne")
    ap.add_argument("--memoire", default="aucune,complete", help="conditions de mémoire, séparées par des virgules")
    ap.add_argument("--connaissance", default="1", help="1 (par défaut : les voisins se connaissent), 0, ou 0,1 pour comparer")
    ap.add_argument("--portrait", default="marques", choices=["marques", "gradue", "items"])
    ap.add_argument("--tirage", default="opposes_zone", choices=["opposes_zone", "opposes", "aleatoire"])
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--nom", default="")
    ap.add_argument("--etiquette", default="")
    ap.add_argument("--syndic", default="argumente", choices=["argumente", "simple"])
    ap.add_argument("--sans-rappels", action="store_true", help="pas de rappel des règles avant chaque réplique")
    ap.add_argument("--reprendre", metavar="ID", help="compléter une expérience interrompue (mêmes arguments)")
    a = ap.parse_args()

    memoires = [m.strip() for m in a.memoire.split(",") if m.strip()]
    for m in memoires:
        if m not in mem.MODES_MEMOIRE:
            ap.error(f"mémoire inconnue : {m} (choix : {', '.join(mem.MODES_MEMOIRE)})")
    conns = [bool(int(x)) for x in a.connaissance.split(",")]
    if a.ids:
        groupes = [[int(i) for i in a.ids.split(",")]]
    else:
        groupes = ad.tirer_groupes(ad.charger_population(), a.groupes, a.graine, a.tirage, config_ag(1), a.taille)
    conds = conditions(memoires, conns)
    print(f"{len(groupes)} groupe(s) × {len(conds)} condition(s) × {a.ag} AG = "
          f"{len(groupes) * len(conds) * a.ag} scènes.")
    exp = lancer(groupes, conds, a.ag, {"backend": a.backend, "modele": a.modele, "base_url": a.base_url,
                                        "temperature": a.temperature, "max_tokens": a.max_tokens, "tours": a.tours,
                                        "sans_reflexion": a.sans_reflexion, "etiquette": a.etiquette,
                                        "portrait": a.portrait, "syndic": a.syndic, "rappels": not a.sans_rappels},
                 a.nom, a.graine, a.tirage, reprendre=a.reprendre)
    print(f"Expérience {exp} terminée : voir l'onglet Expériences du labo.")


if __name__ == "__main__":
    main()
