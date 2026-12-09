"""
Labo des agents - La personnalité « passe »-t-elle ?
====================================================

Avant d'interpréter un effet de la personnalité sur la négociation, il faut
vérifier que la personnalité attribuée à un agent se VOIT dans ce qu'il dit.

Méthode (estimation à l'aveugle) :
  1. Un juge (un modèle de langage) lit UNIQUEMENT la scène, sans les fiches ni
     les traits attribués, et note chaque copropriétaire de 1 à 5 sur les cinq
     traits OCEAN (3 = dans la moyenne, ou rien d'observable).
  2. Pour chaque trait, on corrèle la note perçue avec le score attribué (le z
     du répondant BIG5, ou du tirage pour les anciennes scènes), sur toutes les
     unités (scène, agent).

Lecture des résultats :
  - r de Pearson (avec IC à 95 % par la transformation de Fisher) et rho de
    Spearman, par trait. Un r nettement positif = le trait passe.
  - « décrit » / « non décrit » : avec le portrait « marques », la consigne ne décrit en mots que
    ses 1 à 3 traits marqués (|z| >= 0,6). On regarde séparément si le juge
    perçoit aussi les traits qui ne sont pas décrits.
  - matrice multitrait : un juge qui perçoit vraiment les traits a une
    diagonale (même trait) plus forte que le reste (traits différents).

Limites : un même agent peut apparaître dans plusieurs scènes (unités non
indépendantes, --par-agent fait la moyenne par agent) ; le juge est lui-même
un modèle, avec ses biais (par exemple tout le monde « agréable »).

Les estimations sont rangées dans scenes/perceptions.jsonl (le journal des
scènes n'est jamais réécrit) ; une scène déjà estimée par le même juge est
sautée, sauf avec --refaire.

Exemples :
    python perception.py --backend ollama --modele qwen3.5:4b --max 20
    python perception.py --analyser
    python perception.py --analyser --methode big5 --min-repliques 3 --csv resultats_perception.csv
"""

import argparse
import json
import math
import os
import re
import sys
import threading
from datetime import datetime

import pandas as pd

import journal
from llm import ClientLLM, ErreurLLM

ICI = os.path.dirname(os.path.abspath(__file__))
CHEMIN = os.path.join(ICI, "scenes", "perceptions.jsonl")
_VERROU = threading.Lock()

TRAITS = ["ouverture", "conscienciosite", "extraversion", "agreabilite", "nevrosisme"]
SEUIL_DECRIT = 0.6          # même seuil que personas.SEUIL : au-delà, le trait est décrit dans la consigne
Z95 = 1.959964

DEFINITIONS = """- ouverture : curiosité, goût des idées nouvelles et des solutions originales (5) ;
  préférence pour le connu, le concret, les habitudes (1).
- conscienciosite : organisé, rigoureux, précis sur les chiffres et les règles, fiable (5) ;
  approximatif, désinvolte, peu soucieux des détails (1).
- extraversion : prend la parole, énergique, sûr de lui, entraîne les autres (5) ;
  réservé, bref, discret, en retrait (1).
- agreabilite : conciliant, chaleureux, cherche le compromis, fait confiance (5) ;
  dur, méfiant, critique, campe sur ses positions (1).
- nevrosisme : inquiet, stressé, se plaint, réagit vivement aux contrariétés (5) ;
  calme, serein, posé face aux difficultés (1)."""


# ---------------------------------------------------------------------------
# 1. L'estimation à l'aveugle
# ---------------------------------------------------------------------------
def _consigne():
    return ("Tu es un psychologue spécialiste de la personnalité (modèle des Big Five). "
            "Tu estimes la personnalité de personnes à partir de leurs seules paroles, "
            "sans rien savoir d'autre sur elles. Tu réponds uniquement en JSON.")


def _dialogue(ligne):
    return [d if isinstance(d, (list, tuple)) else [d["locuteur"], d["texte"], False]
            for d in ligne.get("dialogue") or []]


def question(ligne):
    noms = ligne["noms"]
    scene = "\n".join(f"{n} : {t}" for n, t, *_ in _dialogue(ligne))
    gabarit = ", ".join(f'"{n}": {{{", ".join(f"{chr(34)}{t}{chr(34)}: note" for t in TRAITS)}}}' for n in noms)
    return f"""Voici une conversation entre copropriétaires qui négocient des travaux
(le syndic, s'il intervient, n'est pas à évaluer).

LA CONVERSATION
{scene}

Pour CHAQUE copropriétaire ({", ".join(noms)}), estime sa personnalité d'après sa façon
de parler et de négocier dans cette conversation. Note chaque trait de 1 à 5
(demi-points permis), 3 voulant dire « dans la moyenne » ou « rien d'observable » :
{DEFINITIONS}

Juge le comportement, pas la situation financière : refuser une dépense qu'on ne peut
pas payer n'est pas un manque d'agréabilité ; c'est la manière qui compte.

Réponds en JSON, sans rien d'autre :
{{{gabarit}}}"""


def _note(x):
    try:
        return max(1.0, min(5.0, round(float(x) * 2) / 2))
    except (TypeError, ValueError):
        return None


def _cle(t):
    return re.sub(r"[^a-z]", "", t.lower().replace("é", "e").replace("è", "e"))


def estimer(client, ligne):
    """{nom: {trait: note}} pour les copropriétaires d'une scène. Lève ValueError si inexploitable."""
    noms = ligne["noms"]
    if client.backend == "test":                                 # pour tester la chaîne sans modèle
        return {n: {t: 3.0 for t in TRAITS} for n in noms}
    brut = client.repondre(_consigne(), [{"role": "user", "content": question(ligne)}])
    brut = re.sub(r"<think>.*?(</think>|$)", "", brut, flags=re.S)
    m = re.search(r"\{.*\}", brut, re.S)
    if not m:
        raise ValueError("Le juge n'a pas répondu en JSON.")
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        raise ValueError("Le juge a répondu un JSON illisible.") from None
    out = {}
    for n in noms:
        bloc = d.get(n) or d.get(n.split(" ")[0]) or {}
        if not isinstance(bloc, dict):
            continue
        cles = {_cle(k): v for k, v in bloc.items()}
        notes = {t: _note(cles.get(_cle(t))) for t in TRAITS}
        if any(v is not None for v in notes.values()):
            out[n] = notes
    if not out:
        raise ValueError("Le juge n'a donné aucune note exploitable.")
    return out


def enregistrer(scene_id, juge, estimations):
    os.makedirs(os.path.dirname(CHEMIN), exist_ok=True)
    ligne = {"scene_id": scene_id, "date": datetime.now().isoformat(timespec="seconds"),
             "juge": juge, "estimations": estimations}
    with _VERROU, open(CHEMIN, "a", encoding="utf-8") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
    return ligne


def lire():
    """Toutes les estimations : [{scene_id, date, juge, estimations}] (la dernière d'un juge l'emporte)."""
    if not os.path.exists(CHEMIN):
        return []
    out = {}
    with _VERROU, open(CHEMIN, encoding="utf-8") as f:
        for l in f:
            try:
                d = json.loads(l)
                out[(d["scene_id"], d["juge"])] = d
            except (json.JSONDecodeError, KeyError):
                pass
    return list(out.values())


def a_estimer(scenes, juge, refaire=False):
    """Scènes exploitables : jouées par un vrai modèle, sans erreur, avec un dialogue,
    et dont la personnalité jouée est connue."""
    deja = {e["scene_id"] for e in lire() if e["juge"] == juge}
    out = []
    for s in scenes:
        if s.get("backend") == "test" or s.get("erreur") or not s.get("dialogue"):
            continue
        if not isinstance(s.get("personnalites"), list):
            continue
        if not refaire and s["scene_id"] in deja:
            continue
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# 2. L'analyse : traits attribués contre traits perçus
# ---------------------------------------------------------------------------
def tableau(juge=None, min_repliques=1):
    """Une ligne par (scène, agent, juge) : traits attribués (z), traits perçus, nb de répliques."""
    scenes = {s["scene_id"]: s for s in journal.lire()}
    lignes = []
    for e in lire():
        if juge and e["juge"] != juge:
            continue
        s = scenes.get(e["scene_id"])
        if not s:
            continue
        dial = _dialogue(s)
        for k, nom in enumerate(s["noms"]):
            perso = (s.get("personnalites") or [None] * len(s["noms"]))[k]
            percu = e["estimations"].get(nom)
            if not isinstance(perso, dict) or not percu:
                continue
            repl = [t for n, t, *_ in dial if n == nom]
            if len(repl) < min_repliques:
                continue
            r = {"scene_id": s["scene_id"], "juge": e["juge"], "agent": s["ids"][k], "nom": nom,
                 "methode": perso.get("methode"), "portrait": s.get("portrait") or "marques", "modele_scene": f"{s.get('backend')} {s.get('modele') or ''}".strip(),
                 "repliques": len(repl), "mots": sum(len(t.split()) for t in repl)}
            for t in TRAITS:
                r[f"z_{t}"] = perso.get(f"z_{t}")
                r[f"score_{t}"] = perso.get(t)
                r[f"percu_{t}"] = percu.get(t)
            lignes.append(r)
    return pd.DataFrame(lignes)


def correlation(x, y):
    """r de Pearson, IC à 95 % (Fisher), rho de Spearman et p (test bilatéral)."""
    d = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    n = len(d)
    if n < 4 or d["x"].std() == 0 or d["y"].std() == 0:
        return {"n": n, "r": None, "bas": None, "haut": None, "rho": None, "p": None}
    r = float(d["x"].corr(d["y"]))
    rho = float(d["x"].corr(d["y"], method="spearman"))
    rr = max(-0.999999, min(0.999999, r))
    z, se = math.atanh(rr), 1 / math.sqrt(n - 3)
    try:
        from scipy import stats as st
        p = float(st.pearsonr(d["x"], d["y"])[1])
    except ImportError:                                  # approximation normale
        p = math.erfc(abs(z) / se / math.sqrt(2))
    return {"n": n, "r": r, "bas": math.tanh(z - Z95 * se), "haut": math.tanh(z + Z95 * se), "rho": rho, "p": p}


def par_agent(df):
    """Moyenne par agent (unités indépendantes) ; la personnalité d'un agent est la même dans
    toutes ses scènes d'une même méthode."""
    cols = [c for c in df.columns if c.startswith(("z_", "score_", "percu_"))] + ["repliques", "mots"]
    return df.groupby(["juge", "methode", "portrait", "agent", "nom"], as_index=False)[cols].mean()


def analyser(df):
    """{trait: correlation} pour tous, traits décrits, traits non décrits ; matrice multitrait."""
    res = {"unites": len(df), "agents": int(df["agent"].nunique()) if len(df) else 0, "traits": {}}
    for t in TRAITS:
        z, p = df[f"z_{t}"], df[f"percu_{t}"]
        decrit = pd.to_numeric(z, errors="coerce").abs() >= SEUIL_DECRIT
        res["traits"][t] = {"tous": correlation(z, p),
                            "decrit": correlation(z[decrit], p[decrit]),
                            "non_decrit": correlation(z[~decrit], p[~decrit]),
                            "moyenne_percue": float(pd.to_numeric(p, errors="coerce").mean()) if len(df) else None,
                            "ecart_type_percu": float(pd.to_numeric(p, errors="coerce").std()) if len(df) > 1 else None}
    mat = pd.DataFrame(index=TRAITS, columns=TRAITS, dtype=float)
    for a in TRAITS:
        for b in TRAITS:
            mat.loc[a, b] = correlation(df[f"z_{a}"], df[f"percu_{b}"])["r"] if len(df) else None
    res["matrice"] = mat
    diag = [mat.loc[t, t] for t in TRAITS if pd.notna(mat.loc[t, t])]
    hors = [mat.loc[a, b] for a in TRAITS for b in TRAITS if a != b and pd.notna(mat.loc[a, b])]
    res["diagonale"] = sum(diag) / len(diag) if diag else None
    res["hors_diagonale"] = sum(abs(x) for x in hors) / len(hors) if hors else None
    return res


def _f(x, k=2):
    return "  —  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.{k}f}"


def afficher(res, titre=""):
    print(f"\n=== {titre} : {res['unites']} unités (scène, agent), {res['agents']} agents distincts ===")
    print(f"{'trait':<17}{'n':>4} {'r':>6}  {'IC 95 %':<16}{'rho':>6} {'p':>7}   "
          f"{'r décrit (n)':<15}{'r non décrit (n)':<17}{'perçu moy (et)'}")
    for t, d in res["traits"].items():
        a, de, nd = d["tous"], d["decrit"], d["non_decrit"]
        ic = f"[{_f(a['bas'])} ; {_f(a['haut'])}]" if a["r"] is not None else ""
        p = f"{a['p']:.3f}" if a["p"] is not None else "  —"
        print(f"{t:<17}{a['n']:>4} {_f(a['r']):>6}  {ic:<16}{_f(a['rho']):>6} {p:>7}   "
              f"{_f(de['r'])} ({de['n']:>3})   {_f(nd['r'])} ({nd['n']:>3})     "
              f"{d['moyenne_percue'] or 0:.2f} ({d['ecart_type_percu'] or 0:.2f})")
    print("\nMatrice multitrait (lignes : trait attribué z ; colonnes : trait perçu) :")
    print(res["matrice"].round(2).rename(columns=lambda c: c[:6], index=lambda c: c[:15]).to_string())
    print(f"Diagonale moyenne : {_f(res['diagonale'])}   |   hors diagonale (valeur absolue) : "
          f"{_f(res['hors_diagonale'])}")


# ---------------------------------------------------------------------------
# Ligne de commande
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Estimation à l'aveugle des traits OCEAN des agents.")
    ap.add_argument("--backend", default="test", choices=["test", "ollama", "openai", "anthropic"])
    ap.add_argument("--modele")
    ap.add_argument("--base-url")
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--sans-reflexion", action="store_true")
    ap.add_argument("--max", type=int, default=0, help="nombre maximal de scènes à estimer (0 : toutes)")
    ap.add_argument("--refaire", action="store_true", help="réestimer les scènes déjà estimées par ce juge")
    ap.add_argument("--analyser", action="store_true", help="seulement analyser les estimations existantes")
    ap.add_argument("--juge", help="analyser un seul juge (ex. « ollama qwen3.5:4b »)")
    ap.add_argument("--methode", choices=["big5", "tirage"], help="ne garder qu'une méthode de personnalité")
    ap.add_argument("--min-repliques", type=int, default=2,
                    help="ignorer les agents qui ont moins de répliques dans la scène")
    ap.add_argument("--par-agent", action="store_true", help="moyenne par agent avant de corréler")
    ap.add_argument("--csv", help="enregistrer le tableau des unités dans ce fichier")
    a = ap.parse_args()

    if not a.analyser:
        client = ClientLLM(a.backend, a.modele, a.base_url, 0.2, a.max_tokens, a.sans_reflexion)
        nom_juge = f"{a.backend} {a.modele or ''}".strip()
        scenes = a_estimer(journal.lire(), nom_juge, a.refaire)
        if a.max:
            scenes = scenes[:a.max]
        print(f"{len(scenes)} scène(s) à estimer avec {nom_juge}.")
        echecs = 0
        for k, s in enumerate(scenes, 1):
            try:
                est = estimer(client, s)
                enregistrer(s["scene_id"], nom_juge, est)
                print(f"[{k}/{len(scenes)}] {s['scene_id']} : {len(est)}/{len(s['noms'])} agents notés")
            except (ValueError, ErreurLLM) as e:
                echecs += 1
                print(f"[{k}/{len(scenes)}] {s['scene_id']} : échec ({e})", file=sys.stderr)
        if echecs:
            print(f"{echecs} échec(s).")
        a.juge = a.juge or nom_juge

    df = tableau(a.juge, a.min_repliques)
    if a.methode and len(df):
        df = df[df["methode"] == a.methode]
    if df.empty:
        print("Aucune estimation exploitable.")
        return
    if a.csv:
        df.to_csv(a.csv, index=False, encoding="utf-8")
        print(f"Tableau enregistré : {a.csv}")
    for (j, m, po), g in df.groupby(["juge", "methode", "portrait"]):
        g = par_agent(g) if a.par_agent else g
        afficher(analyser(g), f"juge {j}, personnalité {m}, portrait {po}{', moyenne par agent' if a.par_agent else ''}")


if __name__ == "__main__":
    main()
