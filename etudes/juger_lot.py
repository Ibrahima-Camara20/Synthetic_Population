"""
Jugement par lots, et accord entre juges
=========================================

`campagne.py` ne fait pas évaluer les scènes : la génération locale est lente, la
notation passe par une API rapide, et il vaut mieux les découpler. Ce programme
reprend le journal après coup et fait juger les scènes.

Il sert à deux choses :

  1. **noter une campagne** une fois qu'elle a tourné ;
  2. **mesurer l'accord entre deux juges**, en refaisant noter les mêmes scènes
     par un second modèle (`--rejuger`), puis en comparant (`--accord`).

Le second usage est le plus important : tant qu'on ne sait pas si deux juges
s'accordent, on ignore si « scène valide » décrit la scène ou le juge.

    python etudes/juger_lot.py --n 30
    python etudes/juger_lot.py --n 30 --rejuger --modele-juge llama-3.3-70b-versatile
    python etudes/juger_lot.py --accord

Le juge est celui de `adaptateur.client_juge` : variables d'environnement
JUGE_BACKEND / JUGE_MODELE / JUGE_BASE_URL, sinon `agent/relais_juge.json`.
Il doit toujours différer du modèle qui a joué la scène.
"""

import argparse
import collections
import json
import math
import os
import sys
import time

# Les offres gratuites plafonnent le débit : Groq accorde 8 000 jetons par minute sur
# openai/gpt-oss-120b. Une notation consomme de 2 500 à 4 000 jetons, donc deux appels
# lancés coup sur coup suffisent à saturer le quota. On espace les appels : 25 s laisse
# passer un peu plus de deux notations par minute, ce que le quota tolère.
PAUSE_DEFAUT = 25.0

ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
sys.path.insert(0, os.path.join(RACINE, "agent"))

import adaptateur as ad          # noqa: E402
import journal                   # noqa: E402
import juge as J                 # noqa: E402


def evaluations():
    """Toutes les évaluations du fichier, pas seulement la dernière de chaque scène."""
    if not os.path.exists(J.CHEMIN):
        return []
    with open(J.CHEMIN, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def nom_du_juge(e):
    return e.get("juge") or "inconnu"


def accord(evals):
    """Compare les juges sur les scènes que plusieurs ont notées."""
    par_scene = collections.defaultdict(dict)
    for e in evals:
        if not e.get("erreur"):
            par_scene[e["scene_id"]][nom_du_juge(e)] = e
    juges = sorted({j for d in par_scene.values() for j in d})
    if len(juges) < 2:
        print("Un seul juge dans le fichier : relancez avec --rejuger et un autre modèle.")
        print("   juge présent :", juges[0] if juges else "aucun")
        return
    for a, b in [(juges[i], juges[k]) for i in range(len(juges)) for k in range(i + 1, len(juges))]:
        communes = [d for d in par_scene.values() if a in d and b in d]
        if not communes:
            continue
        print(f"\n{a}\n  contre {b}\n  {len(communes)} scène(s) notées par les deux")
        for champ in ("coherence", "naturel"):
            xs = [(d[a].get(champ), d[b].get(champ)) for d in communes]
            xs = [(x, y) for x, y in xs if x is not None and y is not None]
            if len(xs) > 2:
                print(f"    {champ:10} r = {pearson(xs):+.2f}   "
                      f"moyennes {moy([x for x, _ in xs]):.2f} / {moy([y for _, y in xs]):.2f}")
        va = [bool(d[a].get("valide")) for d in communes]
        vb = [bool(d[b].get("valide")) for d in communes]
        memes = sum(x == y for x, y in zip(va, vb))
        print(f"    verdict « valide » identique : {memes}/{len(communes)} "
              f"({100 * memes / len(communes):.0f} %)   kappa = {kappa(va, vb):+.2f}")
        print("    Lecture : un accord faible signifie que la crédibilité mesurée dépend du juge,")
        print("    et doit être annoncée à côté de chaque chiffre qui en découle.")


def moy(x):
    return sum(x) / len(x) if x else float("nan")


def pearson(paires):
    n = len(paires)
    mx, my = moy([x for x, _ in paires]), moy([y for _, y in paires])
    num = sum((x - mx) * (y - my) for x, y in paires)
    dx = math.sqrt(sum((x - mx) ** 2 for x, _ in paires))
    dy = math.sqrt(sum((y - my) ** 2 for _, y in paires))
    return num / (dx * dy) if dx and dy else float("nan")


def kappa(a, b):
    """Kappa de Cohen : accord corrigé du hasard."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=30, help="nombre de scènes à juger")
    p.add_argument("--rejuger", action="store_true",
                   help="inclure les scènes déjà notées (pour un second juge)")
    p.add_argument("--accord", action="store_true", help="ne rien juger, comparer les juges")
    p.add_argument("--experience", help="ne prendre que les scènes de cette expérience")
    p.add_argument("--pause", type=float, default=PAUSE_DEFAUT,
                   help=f"secondes entre deux notations, pour rester sous la limite de "
                        f"débit de l'API (défaut {PAUSE_DEFAUT:.0f})")
    p.add_argument("--inclure-test", action="store_true",
                   help="noter aussi les scènes jouées sur le backend « test » "
                        "(répliques scriptées : leur note ne mesure rien)")
    p.add_argument("--backend-juge")
    p.add_argument("--modele-juge")
    p.add_argument("--base-url-juge")
    o = p.parse_args()

    if o.accord:
        accord(evaluations())
        return

    lignes = [l for l in journal.lire() if l.get("dialogue")]
    if o.experience:
        lignes = [l for l in lignes if str(l.get("experience")) == o.experience]
    if not o.inclure_test:
        # Une scène jouée en mode test contient des répliques construites à partir des fiches,
        # pas produites par un modèle : la noter consomme du quota sans rien mesurer.
        avant = len(lignes)
        lignes = [l for l in lignes if str(l.get("backend", "")).lower() != "test"]
        if avant != len(lignes):
            print(f"{avant - len(lignes)} scène(s) en mode test écartée(s) "
                  f"(--inclure-test pour les garder)")
    deja = {e["scene_id"] for e in evaluations()
            if not o.rejuger and not e.get("erreur")}
    if not o.rejuger:
        lignes = [l for l in lignes if l.get("scene_id") not in deja]
    lignes = lignes[-o.n:]
    if not lignes:
        print("Aucune scène à juger.")
        return

    df = ad.charger_population()
    minutes = len(lignes) * o.pause / 60
    print(f"{len(lignes)} scène(s) à juger — une toutes les {o.pause:.0f} s pour rester sous "
          f"la limite de débit, soit ~{minutes:.0f} min\n")
    ok = rate = 0
    for i, l in enumerate(lignes, 1):
        if i > 1 and o.pause > 0:
            time.sleep(o.pause)
        sid = l.get("scene_id", "?")
        try:
            ev = ad.juger_scene(l, df, l.get("backend", "ollama"), l.get("modele"),
                                l.get("base_url"), True,
                                backend_juge=o.backend_juge, modele_juge=o.modele_juge,
                                base_url_juge=o.base_url_juge)
            J.enregistrer(sid, ev)
            fid = [v for v in (ev.get("fidelite") or {}).values() if v is not None]
            print(f"  {i:3}/{len(lignes)}  {sid}  "
                  f"fidélité {moy(fid):.1f}  cohérence {ev.get('coherence')}  "
                  f"naturel {ev.get('naturel')}  {'valide' if ev.get('valide') else 'NON valide'}")
            ok += 1
        except Exception as e:                                   # noqa: BLE001
            print(f"  {i:3}/{len(lignes)}  {sid}  ÉCHEC : {type(e).__name__} : {e}")
            rate += 1
    print(f"\n{ok} jugée(s), {rate} en échec.")
    if ok:
        print("Pour comparer deux juges : relancez avec --rejuger et un autre modèle, "
              "puis --accord.")


if __name__ == "__main__":
    main()