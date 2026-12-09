"""
Labo des agents - Contrôle des montants cités, selon leur contexte
=================================================================

L'ancien contrôle (juge.verifier_chiffres_ancien) acceptait un montant s'il
correspondait à N'IMPORTE QUEL montant juste de la scène : avec des dizaines de
montants justes entre 10 et 500 €, un montant pris au hasard passait dans ~40 %
des cas. Il ignorait aussi les montants écrits en lettres.

Ici, chaque montant est jugé d'après la phrase où il est cité :

1. LECTURE : montants en chiffres (« 4 000 € », « 75 euros »), en lettres
   (« cent quatre-vingt-dix euros »), et nombres sans « € » dans une énumération
   d'argent (« 175 euros : 208 pour les urgences, 100 pour le hall »).

2. CONTEXTE, cherché dans la proposition qui entoure le montant :
   - la NATURE : hausse mensuelle (« par mois », « mensuel ») ; coût total ou annuel
     (« au total », « par an », « devis », « coûte ») ; revenu (« je gagne », « ma pension ») ;
   - la PERSONNE : celui qui parle (« pour moi », « me ferait », « mes charges »),
     son interlocuteur (« pour vous », « votre hausse »), ou un agent nommé ;
   - l'OPTION : les postes cités (urgent, hall, ascenseur, visiophone, « tout le
     projet ») et l'étalement (« sur deux ans »).

3. JUGEMENT : le montant est comparé aux seuls montants justes qui ont un sens
   dans ce contexte (ex. « par mois pour moi, sur deux ans » : les hausses
   mensuelles de celui qui parle, pour les options étalées sur deux ans). Ce qui
   manque au contexte n'est pas restreint (ex. personne inconnue : tous les agents).
   Ne sont jamais comptés comme inventés :
   - un montant déjà cité par le SYNDIC (calculé par le programme) ;
   - un montant faux déjà cité par un AUTRE agent : l'erreur est comptée chez lui ;
   - un montant présenté comme celui d'un autre (« votre chiffre de 125 € »,
     « vous dites 250 € ») : l'agent rapporte, il n'invente pas.
   Toujours justes : le revenu et la limite de la personne concernée ; un écart entre deux
   options (« 106 € de moins que tout le projet ») si la phrase parle d'écart.
   Une phrase est coupée aux articulations (« mais », « alors que ») ; un nom en apostrophe
   (« Monsieur Perrin, … ») ne désigne pas la personne dont on parle.
   Tolérance : 2 % (1 € au moins) ; 5 % si « environ » ; 10 % pour un chiffre rond.

Chaque montant est rendu avec son contexte et le montant juste le plus proche,
pour qu'on puisse relire les décisions. « hasard » = part des montants entiers de
5 à 500 € qui seraient acceptés dans le même contexte : plus elle est basse, plus
le contrôle est sévère.
"""

import re
import unicodedata

import negociation as nego

TOLERANCE, TOLERANCE_APPROX, TOLERANCE_ROND = 0.02, 0.05, 0.10


# ---------------------------------------------------------------------------
# 1. Lecture des montants
# ---------------------------------------------------------------------------
UNITES = {"zéro": 0, "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7,
          "huit": 8, "neuf": 9, "dix": 10, "onze": 11, "douze": 12, "treize": 13, "quatorze": 14,
          "quinze": 15, "seize": 16, "vingt": 20, "vingts": 20, "trente": 30, "quarante": 40,
          "cinquante": 50, "soixante": 60, "septante": 70, "huitante": 80, "octante": 80,
          "nonante": 90}
MOTS_NOMBRE = set(UNITES) | {"cent", "cents", "mille", "et"}


def lettres_en_nombre(mots):
    """['cent', 'quatre', 'vingt', 'dix'] -> 190 ; None si ce n'est pas un nombre."""
    total, courant, vu = 0, 0, False
    for m in mots:
        if m == "et":
            continue
        if m in UNITES:
            v = UNITES[m]
            if v == 20 and courant % 100 == 4:                 # quatre-vingt(s)
                courant = courant - 4 + 80
            else:
                courant += v
            vu = True
        elif m in ("cent", "cents"):
            courant = (courant or 1) * 100
            vu = True
        elif m == "mille":
            total += (courant or 1) * 1000
            courant = 0
            vu = True
        else:
            return None
    return total + courant if vu else None


CHIFFRES = re.compile(r"(\d{1,3}(?:[  \xa0.]\d{3})+|\d+)(?:[,.](\d{1,2}))?\s*(?:€|euros?\b)", re.I)
LETTRES = re.compile(r"\b((?:(?:" + "|".join(sorted(MOTS_NOMBRE, key=len, reverse=True)) +
                     r")[\s-]+)*(?:" + "|".join(sorted(MOTS_NOMBRE - {"et"}, key=len, reverse=True)) +
                     r"))\s+euros?\b", re.I)
# « 208 pour les urgences », « 100 pour le hall » : nombre nu suivi d'un poste
NU_POSTE = re.compile(r"\b(\d{2,5})\s+(?:€\s+)?(?:pour|sur|de)\s+(?:les?|la|l'|l’)\s*(urgen\w*|réparation\w*|hall|ascenseur|"
                      r"visiophone|rénovation)", re.I)


def extraire(texte):
    """[(montant, début, fin)] de tous les montants d'un texte, sans doublon."""
    vus, out = set(), []

    def ajouter(x, a, b):
        if not any(a < f and b > d for d, f in vus):
            vus.add((a, b))
            out.append((x, a, b))
    for m in CHIFFRES.finditer(texte):
        ent = re.sub(r"[  \xa0.]", "", m.group(1))
        ajouter(float(ent + ("." + m.group(2) if m.group(2) else "")), m.start(), m.end())
    for m in LETTRES.finditer(texte):
        x = lettres_en_nombre(re.split(r"[\s-]+", m.group(1).lower()))
        if x is not None:
            ajouter(float(x), m.start(), m.end())
    for m in NU_POSTE.finditer(texte):
        ajouter(float(m.group(1)), m.start(1), m.end(1))
    return sorted(out, key=lambda t: t[1])


# ---------------------------------------------------------------------------
# 2. Le contexte d'un montant
# ---------------------------------------------------------------------------
def _sans_accents(t):
    return "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")


COUPURES = re.compile(r",?\s+(?:mais|tout en|alors que|sauf|en revanche|par contre|tandis que)\s+", re.I)


def proposition(texte, debut, fin):
    """La portion de phrase autour du montant : entre les limites de phrase (. ! ? ;), les
    deux-points, et les articulations qui changent de sujet (« mais », « alors que »…)."""
    gauche = max(texte.rfind(c, 0, debut) for c in ".!?;:") + 1
    droite = [texte.find(c, fin) for c in ".!?;"]
    droite = min([d for d in droite if d >= 0] or [len(texte)])
    for m in COUPURES.finditer(texte, gauche, droite):
        if m.end() <= debut:
            gauche = m.end()
        elif m.start() >= fin:
            droite = m.start()
            break
    return texte[gauche:droite]


POSTES_MOTS = {"urgent": ("urgen", "fuite", "reparation", "porte du local", "infiltration", "electricite"),
               "hall": ("hall", "carrelage", "eclairage", "boites aux lettres"),
               "ascenseur": ("ascenseur",),
               "visiophone": ("visiophone", "interphone")}
TOUT = ("tout le projet", "l'ensemble", "tous les travaux", "tous les postes", "le projet complet",
        "projet global", "le tout", "tout mettre", "quatre postes")
ETALEMENT = {1: (r"\b(?:sur|en)\s+(?:1|un)\s+an\b", r"tout de suite", r"cette annee", r"d'un coup"),
             2: (r"\b(?:sur|en)\s+(?:2|deux)\s+ans\b",),
             3: (r"\b(?:sur|en)\s+(?:3|trois)\s+ans\b",)}


VOCATIF = re.compile(r"\b(?:monsieur|madame|mademoiselle|m\.|mme)\s+[\w'-]+(?:\s+[A-Z][\w'-]+)?|^\s*[\w'-]+\s*,")
NATURES = {
    "revenu": r"revenu|salaire|pension|je gagne|gagne[sz]? |touche[sz]? |\bavec mes \d",
    "mensuel": r"par mois|mensuel|/mois|chaque mois|\bhausse\b|augmentation|de plus\b|charges|quote-part",
    "total": r"au total|en tout|total|devis|\bbudget|cout total|cout du|cout des|par an\b|annuel|chaque annee",
}
ECART = r"de moins|de plus que|d'ecart|de difference|d'economie|economise|en moins|la difference"


def contexte(clause, locuteur, agents):
    """{natures (set ou None), personnes (indices ou None), postes (set ou None), annees (set ou None),
    ecart, approx, rapporte}."""
    c = _sans_accents(clause)
    noms = [f"{p['prenom']} {p['nom']}" for p in agents]
    moi = noms.index(locuteur) if locuteur in noms else None
    autres = [k for k in range(len(agents)) if k != moi]

    c_nat = re.sub(r"\b(?:mon|ma|mes|votre|vos|notre|son|leur) budget", " ", c)   # « mon budget » : pas le budget des travaux
    natures = {n for n, motif in NATURES.items() if re.search(motif, c_nat)}
    if "total" in natures and re.search(r"(?:hausse|augmentation) total", c):
        natures.add("mensuel")                                    # « hausse totale » : souvent mensuelle

    sans_vocatif = VOCATIF.sub(" ", c)                            # « Monsieur Perrin, … » : on lui parle
    personnes = set()
    for k, p in enumerate(agents):
        if k != moi and (_sans_accents(p["prenom"]) in sans_vocatif or _sans_accents(p["nom"]) in sans_vocatif):
            personnes.add(k)
    if moi is not None and re.search(
            r"pour moi|me (?:ferait|fait|coute|couterait|revient|reviendrait)|\bmes charges|\bma (?:hausse|part|limite)"
            r"|\bmon (?:budget|plafond|revenu|salaire)|\bje (?:paie|paierai|paierais|payerai|ne peux|n'accepte|refuse|peux)"
            r"|\bj'(?:aurai|aurais|accepte)|\bmes \d|\bmes (?:moyens|limites)", c):
        personnes.add(moi)
    if re.search(r"pour vous|vous (?:ferait|fait|coute|couterait|revient|reviendrait)|\bvos charges|\bvotre (?:hausse|part|budget|limite)", c):
        personnes.update(autres if not personnes - {moi} else [])

    postes = set()
    for k, mots in POSTES_MOTS.items():
        if any(m in c for m in mots):
            postes.add(k)
    if any(t in c for t in TOUT):
        postes = set(POSTES_MOTS)
    annees = {n for n, motifs in ETALEMENT.items() if any(re.search(m, c) for m in motifs)}

    rapporte = bool(re.search(r"votre (?:chiffre|calcul|montant|proposition)|vous (?:dites|avez dit|parlez|annoncez|proposez)"
                              r"|selon vous|d'apres vous|vos \d|le syndic|il a dit|elle a dit", c))
    approx = bool(re.search(r"environ|a peu pres|pres de|presque|autour de|dans les|quelque", c))
    return {"natures": natures or None, "personnes": sorted(personnes) or None, "postes": postes or None,
            "annees": annees or None, "ecart": bool(re.search(ECART, c)), "approx": approx, "rapporte": rapporte}


# ---------------------------------------------------------------------------
# 3. Les montants justes pour un contexte
# ---------------------------------------------------------------------------
def _options_compatibles(ctx, R):
    """Options (postes, étalement) qui collent aux postes et à l'étalement cités.
    Postes cités = l'option elle-même (avec l'urgent, toujours voté) ou un poste seul."""
    opts = list(nego.options(R))
    if ctx["annees"]:
        opts = [o for o in opts if o[1] in ctx["annees"] or (o[0] == ("urgent",) and o[1] == 1)]
    if ctx["postes"]:
        voulus = set(ctx["postes"]) | {"urgent"}
        opts = [o for o in opts if set(o[0]) == voulus]
    return opts


def montants_justes(ctx, agents, enjeux, R):
    """Les montants qu'un agent peut citer à bon droit DANS CE CONTEXTE."""
    qui = ctx["personnes"] if ctx["personnes"] is not None else list(range(len(agents)))
    natures = ctx["natures"] or {"revenu", "mensuel", "total"}
    justes = set()
    annees = sorted(ctx["annees"]) if ctx["annees"] else nego.ETALEMENTS
    postes_seuls = sorted(ctx["postes"]) if ctx["postes"] else list(R["postes"])
    opts = _options_compatibles(ctx, R)

    for k in qui:                                                   # son revenu et sa limite : toujours justes
        justes.update([agents[k]["revenu_mensuel"], nego.profil(agents[k], enjeux[k], R)["plafond"]])
    if "mensuel" in natures:
        for k in qui:
            p, e = agents[k], enjeux[k]
            mens = [nego.mensuel(p, *o, R) for o in opts]
            justes.update(mens)
            for x in postes_seuls:                                  # un poste seul : « 208 pour les urgences »
                justes.update(nego.mensuel(p, [x], n if x != "urgent" or not R.get("urgent_immediat") else 1, R)
                              for n in annees)
            justes.add(e.get("mensuel", 0))
            if ctx["ecart"]:                                        # « 106 € de moins que tout le projet »
                tous = [nego.mensuel(p, *o, R) for o in nego.options(R)]
                justes.update(abs(u - v) for u in tous for v in tous if u != v)
    if "total" in natures:
        budget = sum(v["cout"] for v in R["postes"].values())
        justes.update([budget, *(v["cout"] for v in R["postes"].values())])
        justes.update(R["postes"][x]["cout"] / n for x in postes_seuls for n in annees)
        for o in opts:
            justes.update([nego.cout_option(o, R), nego.cout_option(o, R) / o[1], nego.cout_annuel(o, R)])
        for k in qui:                                               # part annuelle de l'agent
            justes.add(enjeux[k].get("part_annuelle", 0))
            justes.update(12 * nego.mensuel(agents[k], *o, R) for o in opts)
    return sorted(x for x in justes if x)


def _accepte(x, justes, approx):
    """Tolérance : 2 % (1 € au moins) ; 5 % si « environ » ; 10 % pour un chiffre rond
    (multiple de 10 €, 5 % pour un multiple de 5 €), qu'on cite naturellement à la place d'un
    montant exact."""
    tol = TOLERANCE_APPROX if approx else TOLERANCE
    if x >= 20 and x % 10 == 0:
        tol = max(tol, TOLERANCE_ROND)
    elif x >= 20 and x % 5 == 0:
        tol = max(tol, TOLERANCE_APPROX)
    return any(abs(x - v) <= max(1.0, tol * v) for v in justes)


def _hasard(justes, approx):
    return sum(_accepte(x, justes, approx) for x in range(5, 501)) / 496


# ---------------------------------------------------------------------------
# 4. Le contrôle d'une scène
# ---------------------------------------------------------------------------
def verifier(dialogue, agents, enjeux, R, detail=True):
    """{"montants", "inventes", "exemples", "rapportes", "hasard", "methode": "contexte", "detail"}."""
    noms = [f"{p['prenom']} {p['nom']}" for p in agents]
    du_syndic, cites, inventes, rapportes, hasards, lignes = [], 0, [], 0, [], []
    deja = {}                                                      # montant -> premier agent qui l'a cité
    for k, (nom, texte, *_) in enumerate(dialogue):
        montants = extraire(texte)
        if nom not in noms:                                         # le syndic : chiffres du programme
            du_syndic += [x for x, *_ in montants]
            continue
        for x, a, b in montants:
            if x < 5:
                continue
            clause = proposition(texte, a, b)
            ctx = contexte(clause, nom, agents)
            justes = montants_justes(ctx, agents, enjeux, R)
            ok = _accepte(x, justes, ctx["approx"])
            if not ok and _accepte(x, du_syndic, False):
                ok = True                                           # reprend un chiffre du syndic
            repris = not ok and any(abs(x - v) <= max(1.0, TOLERANCE * v) and qui != nom for v, qui in deja.items())
            if not ok and (ctx["rapporte"] or repris):
                rapportes += 1
                verdict = "rapporte"                                # l'erreur est comptée chez qui l'a dite
            else:
                cites += 1
                verdict = "juste" if ok else "invente"
                hasards.append(_hasard(justes, ctx["approx"]))
                if not ok:
                    inventes.append(f"{nom.split(' ')[0]} : {x:g} €")
            deja.setdefault(x, nom)
            if detail:
                proche = min(justes, key=lambda v: abs(v - x)) if justes else None
                lignes.append({"replique": k, "locuteur": nom, "montant": x, "verdict": verdict,
                               "contexte": " ".join(clause.split())[:160],
                               "natures": sorted(ctx["natures"]) if ctx["natures"] else None,
                               "personnes": [noms[i] for i in ctx["personnes"]] if ctx["personnes"] else None,
                               "postes": sorted(ctx["postes"]) if ctx["postes"] else None,
                               "annees": sorted(ctx["annees"]) if ctx["annees"] else None,
                               "juste_le_plus_proche": round(float(proche), 2) if proche is not None else None,
                               "ecart_pct": round(100 * abs(x - proche) / proche, 1) if proche else None})
    res = {"montants": cites, "inventes": len(inventes), "exemples": inventes[:6], "rapportes": rapportes,
           "hasard": round(sum(hasards) / len(hasards), 3) if hasards else None, "methode": "contexte"}
    if detail:
        res["detail"] = lignes
    return res
