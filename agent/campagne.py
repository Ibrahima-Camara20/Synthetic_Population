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


def lancer(groupes, conds, nb_ag=3, reglages=None, nom="", graine=0, tirage="opposes_zone",
           afficher=print):
    """Joue l'expérience ; renvoie son identifiant. reglages : arguments de ad.lancer_scene
    (backend, modele, tours…)."""
    reglages = dict(reglages or {})
    df = ad.charger_population()
    exp = "c" + uuid.uuid4().hex[:5]
    rng = np.random.default_rng(graine)
    total, fait = len(groupes) * len(conds) * nb_ag, 0
    for g, ids in enumerate(groupes, 1):
        agents = [ad.agent(df, i) for i in ids]
        for j in rng.permutation(len(conds)):                 # ordre des conditions tiré au hasard
            c = conds[j]
            campagne = f"{exp}-g{g}-{c['memoire']}-{int(c['connaissance'])}"
            for n in range(1, nb_ag + 1):
                cfg = config_ag(n)
                r = ad.lancer_scene(agents, config=cfg, memoire=c["memoire"], connaissance=c["connaissance"],
                                    campagne=campagne, numero_ag=n,
                                    **{k: v for k, v in reglages.items() if k != "etiquette"})
                ligne = journal.ajouter(r, serie=exp, etiquette=reglages.get("etiquette", ""),
                                        experience=exp, experience_nom=nom or f"Campagne {exp}",
                                        variante=c["nom"], variante_rang=j, unite=f"{g}-ag{n}",
                                        mode_agents=tirage,
                                        reglages_variante={"reglages": {k: v for k, v in reglages.items()
                                                                        if k in ("backend", "modele", "temperature", "tours", "portrait")}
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
    ap.add_argument("--tours", type=int, default=12)
    ap.add_argument("--sans-reflexion", action="store_true", default=True)
    ap.add_argument("--groupes", type=int, default=5, help="nombre de groupes tirés")
    ap.add_argument("--ids", help="un groupe imposé, ex. 12,345")
    ap.add_argument("--taille", type=int, default=2, choices=[2, 3])
    ap.add_argument("--ag", type=int, default=len(SUITE_AG), help="nombre d'AG par campagne")
    ap.add_argument("--memoire", default="aucune,complete", help="conditions de mémoire, séparées par des virgules")
    ap.add_argument("--connaissance", default="0", help="0, 1 ou 0,1")
    ap.add_argument("--portrait", default="marques", choices=["marques", "gradue", "items"])
    ap.add_argument("--tirage", default="opposes_zone", choices=["opposes_zone", "opposes", "aleatoire"])
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--nom", default="")
    ap.add_argument("--etiquette", default="")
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
                                        "portrait": a.portrait},
                 a.nom, a.graine, a.tirage)
    print(f"Expérience {exp} terminée : voir l'onglet Expériences du labo.")


if __name__ == "__main__":
    main()
