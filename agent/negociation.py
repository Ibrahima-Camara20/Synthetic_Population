"""
Population synthétique - Partie 2 : négocier jusqu'à un terrain d'entente
=========================================================================

Pour qu'un compromis soit possible, il faut :
  1. quelque chose à négocier : le projet est découpé en POSTES votables
     séparément, et le paiement des postes non urgents peut être ÉTALÉ sur
     1, 2 ou 3 ans (les réparations urgentes se paient tout de suite, sur 1 an,
     sauf avec l'ancienne règle paiement.urgent_immediat = False) ;
  2. une marge de manœuvre pour chaque persona, CALCULÉE depuis sa fiche :
     un plafond mensuel (part du revenu), les postes auxquels elle tient
     absolument, ceux qu'elle peut sacrifier ;
  3. vérifier qu'une ZONE D'ACCORD existe : au moins une option (postes +
     étalement) acceptable pour les deux.

Le dialogue s'arrête quand les deux agents signalent l'accord ([ACCORD]).
S'ils s'enlisent, le syndic propose un compromis tiré de la zone d'accord.
À la fin, on extrait l'accord et on VÉRIFIE qu'il respecte les limites des deux.

Tout dépend de « règles » construites par regles(scenario, marges) :
  - le coût de chaque poste est une part fixe du budget annuel du scénario
    (urgent 4/30, hall 8/30, ascenseur 15/30, visiophone 3/30) ;
  - les plafonds (en % du revenu) par position sont réglables depuis le labo ;
  - la hausse mensuelle d'une option est celle de la PREMIÈRE année (la plus lourde,
    puisque l'urgent y est payé en entier) : c'est elle qu'on compare au plafond.
"""

import difflib
import itertools
import json
import re

import memoire
import personas

# ---------------------------------------------------------------------------
# Ce qui se négocie
# ---------------------------------------------------------------------------
PARTS = {"urgent": 4, "hall": 8, "ascenseur": 15, "visiophone": 3}      # sur 30
LIBELLES = {
    "urgent": ("les réparations urgentes ({urgent})", "réparations urgentes"),
    "hall": ("la rénovation du hall (éclairage, carrelage, boîtes aux lettres)", "rénovation du hall"),
    "ascenseur": ("le remplacement de l'ascenseur", "nouvel ascenseur"),
    "visiophone": ("l'installation d'un visiophone", "visiophone"),
}
ETALEMENTS = [1, 2, 3]       # nombre d'années sur lesquelles on étale le paiement

# Plafond de hausse mensuelle acceptable, en % du revenu (HYPOTHÈSES, réglables)
MARGES = {"contre": 5.0, "partage": 6.0, "pour": 10.0}


def regles(scenario=None, marges=None, urgent_immediat=True):
    """Postes (coûts calés sur le budget du scénario) et plafonds par position.
    urgent_immediat : les réparations urgentes se paient sur 1 an, quel que soit l'étalement
    (False : ancienne règle, tout le projet est étalé ; scènes jouées avant décembre 2026)."""
    scenario = scenario or {}
    budget = float(scenario.get("budget_annuel", 30000))
    urgent = scenario.get("urgent", "fuite au sous-sol, porte du local poubelles")
    postes = {k: {"libelle": LIBELLES[k][0].format(urgent=urgent), "court": LIBELLES[k][1],
                  "cout": round(budget * PARTS[k] / sum(PARTS.values()))} for k in PARTS}
    m = {**MARGES, **{k: float(v) for k, v in (marges or {}).items() if k in MARGES}}
    return {"postes": postes, "plafond": {k: v / 100 for k, v in m.items()}, "marges_pct": m,
            "urgent_immediat": bool(urgent_immediat)}


REGLES_DEFAUT = regles()


def cout_premiere_annee(postes, annees=1, R=REGLES_DEFAUT):
    """Ce que la copropriété paie la première année : l'urgent en entier (règle urgent_immediat),
    les autres postes divisés par le nombre d'années d'étalement."""
    if R.get("urgent_immediat", False):
        return sum(R["postes"][x]["cout"] / (1 if x == "urgent" else annees) for x in postes)
    return sum(R["postes"][x]["cout"] for x in postes) / annees


def mensuel(p, postes, annees=1, R=REGLES_DEFAUT):
    """Hausse mensuelle des charges pour la persona p (la première année, la plus lourde)."""
    return p["tantiemes"] / 1000 * cout_premiere_annee(postes, annees, R) / 12


def profil(p, e, R=REGLES_DEFAUT):
    """Marge de négociation d'une persona, déduite de sa fiche et de sa position e."""
    pos = e["position"]
    sante = p.get("sante", "bonne sante") != "bonne sante" and p["etage"] >= 2
    haut = p["etage"] >= 3
    if pos == "pour":
        priorites = ["ascenseur", "hall", "visiophone"] if (haut or sante) else ["hall", "ascenseur", "visiophone"]
        indispensables = ["urgent", priorites[0]]
    else:
        priorites = ["ascenseur"] if sante else []
        indispensables = ["urgent"] + (["ascenseur"] if sante else [])
    plafond = R["plafond"][pos] * p["revenu_mensuel"]
    plafond = max(plafond, mensuel(p, ["urgent"], 1, R))      # tout le monde accepte l'urgent
    sacrifiables = [x for x in R["postes"] if x not in indispensables]
    return {"plafond": round(plafond, 2), "indispensables": indispensables, "priorites": priorites,
            "sacrifiables": sacrifiables, "position": pos}


def options(R=REGLES_DEFAUT):
    """Toutes les options : un ensemble de postes (toujours avec l'urgent) et un étalement.
    Avec urgent_immediat, l'urgent seul ne s'étale pas : une seule option (urgent, 1 an)."""
    autres = [x for x in R["postes"] if x != "urgent"]
    for k in range(len(autres) + 1):
        for combo in itertools.combinations(autres, k):
            for n in ([1] if (not combo and R.get("urgent_immediat", False)) else ETALEMENTS):
                yield (("urgent",) + combo, n)


def cout_option(option, R=REGLES_DEFAUT):
    return sum(R["postes"][x]["cout"] for x in option[0])


def acceptable(p, prof, option, R=REGLES_DEFAUT):
    postes, n = option
    return (all(x in postes for x in prof["indispensables"])
            and mensuel(p, postes, n, R) <= prof["plafond"] + 0.5)


def zone_groupe(agents, profils, R=REGLES_DEFAUT):
    """Options acceptables pour TOUS les agents, de la plus ambitieuse à la plus modeste
    (plus de travaux d'abord, puis paiement le moins étalé)."""
    zone = [o for o in options(R) if all(acceptable(p, pr, o, R) for p, pr in zip(agents, profils))]
    return sorted(zone, key=lambda o: (-cout_option(o, R), o[1]))


def zone_accord(a, pa, b, pb, R=REGLES_DEFAUT):
    """Options acceptables pour les deux (cas de deux agents)."""
    return zone_groupe([a, b], [pa, pb], R)


def cout_annuel(option, R=REGLES_DEFAUT):
    """Coût du projet la première année (toute la copropriété) : l'échelle commune pour comparer
    les propositions."""
    return cout_premiere_annee(option[0], option[1], R)


def position_dans_zone(option, zone, R=REGLES_DEFAUT):
    """0 = l'option la plus modeste de la zone (avantage « contre »), 1 = la plus ambitieuse
    (avantage « pour »). None si l'option est hors zone ou la zone n'a qu'un coût."""
    if option is None or option not in zone:
        return None
    couts = [cout_annuel(o, R) for o in zone]                 # coût de la première année
    lo, hi = min(couts), max(couts)
    if hi == lo:
        return None
    return round((cout_annuel(option, R) - lo) / (hi - lo), 3)


def _liste(noms):
    return noms[0] if len(noms) == 1 else ", ".join(noms[:-1]) + " et " + noms[-1]


def texte_option(option, R=REGLES_DEFAUT):
    postes, n = option
    noms = [R["postes"][x]["court"] for x in postes]
    if R.get("urgent_immediat", False) and "urgent" in postes:
        autres = [R["postes"][x]["court"] for x in postes if x != "urgent"]
        if not autres:
            return "réparations urgentes seulement, payées tout de suite"
        if n == 1:
            return f"{_liste(noms)}, payés sur 1 an"
        return f"réparations urgentes payées tout de suite, plus {_liste(autres)} avec un paiement étalé sur {n} ans"
    return f"{_liste(noms)}, payés sur {n} an{'s' if n > 1 else ''}"


def euros(x):
    return f"{round(x):,}".replace(",", " ") + " €"


# ---------------------------------------------------------------------------
# Consignes
# ---------------------------------------------------------------------------
def _presenter(autres):
    """« X, 52 ans, une autre copropriétaire de l'immeuble » ; liste pour 2 interlocuteurs ou plus."""
    def un(a):
        qui = 'une autre copropriétaire' if a['sexe_fiche'] == 'femme' else 'un autre copropriétaire'
        return f"{a['prenom']} {a['nom']}, {a['age_annees']} ans, {qui} de l'immeuble"
    if len(autres) == 1:
        return un(autres[0])
    return "; ".join(un(a) for a in autres[:-1]) + " ; et " + un(autres[-1])


def consigne(p, autres, e, prof, scenario, commence=False, R=REGLES_DEFAUT, connaissance=1, souvenirs="", portrait="marques"):
    """Prompt système d'un agent. `autres` : la ou les autres personas (une seule = scène à deux).
    connaissance : 0 = l'agent ne connaît de ses voisins que nom et âge ; 1 = il connaît aussi
    ce que tout voisin observe (voir memoire.py).
    souvenirs : bloc de souvenirs des assemblées précédentes (memoire.bloc_souvenirs), ou ""."""
    if isinstance(autres, dict) or hasattr(autres, "keys"):          # compatibilité : un seul interlocuteur
        autres = [autres]
    groupe = len(autres) > 1
    lignes_couts = "\n".join(
        f"- {v['libelle']} : {euros(v['cout'])} au total, soit {euros(mensuel(p, [k], 1, R))} par mois pour toi "
        f"si on paie sur 1 an" for k, v in R["postes"].items())
    tout = mensuel(p, list(R["postes"]), 1, R)
    etalement = ("Les réparations urgentes se paient tout de suite (sur 1 an). Les autres postes peuvent être\n"
                 "étalés sur 1, 2 ou 3 ans (étaler divise leur part de la hausse mensuelle d'autant)."
                 if R.get("urgent_immediat", False) else
                 "Le paiement peut être étalé sur 1, 2 ou 3 ans (étaler divise la hausse mensuelle d'autant).")
    indisp = ", ".join(R["postes"][x]["court"] for x in prof["indispensables"])
    sacri = ", ".join(R["postes"][x]["court"] for x in prof["sacrifiables"]) or "rien"
    ensemble = "à trois" if len(autres) == 2 else "ensemble"
    regle_groupe = ("\n- Une proposition n'est retenue que si TOUS l'acceptent : tiens compte de chacun."
                    "\n- Les répliques des autres sont précédées de leur nom ; adresse-toi à qui tu veux."
                    if groupe else "")
    return f"""Tu joues {p['prenom']} {p['nom']} dans une courte scène de théâtre réaliste.

TA FICHE (pour toi seul, ne la récite jamais)
{personas.texte_fiche(p, portrait)}

LA SITUATION
Lieu : {scenario['lieu']}.
Tu discutes avec {_presenter(autres)}.
{memoire.bloc_voisins(p, autres, connaissance)}{souvenirs}Le syndic propose quatre postes de travaux. L'assemblée peut les voter un par un.
{etalement}
{lignes_couts}
Tout le projet sur 1 an : {euros(tout)} de plus par mois pour toi.

TA POSITION DE DÉPART
{e['objectif']}

TA MARGE DE NÉGOCIATION (secrète : ne l'annonce pas d'emblée)
- Tu ne peux pas accepter plus de {euros(prof['plafond'])} de hausse par mois.
- Tu tiens absolument à : {indisp}.
- Tu peux renoncer à : {sacri}.
- Ne dis jamais le montant de ta limite : dis seulement si une proposition est trop chère pour toi.

LE BUT DE CETTE CONVERSATION
Vous voulez arriver {ensemble} à UNE proposition précise à présenter à l'assemblée générale.
- Fais des propositions concrètes : quels postes, payés sur combien d'années.
- Écoute celles des autres et fais des concessions sur ce qui compte moins pour toi.
- Avant de répondre à une proposition, calcule ce qu'elle te coûte par mois. Si c'est au plus
  {euros(prof['plafond'])} et qu'elle contient {indisp}, accepte-la, même si elle n'est pas idéale.
- Refuse ce qui dépasse ta marge, avec ton caractère, et propose autre chose.
- Quand vous êtes d'accord sur une proposition précise, termine ta réplique par [ACCORD].
  N'écris [ACCORD] que si tu acceptes vraiment la dernière proposition.{regle_groupe}

COMMENT JOUER
- Montre ta personnalité par ta façon de parler et de négocier, ne la décris jamais.
- Ne te présente pas, n'énumère pas tes caractéristiques, ne dis pas « en tant que… ».
- Une à trois phrases par réplique (60 mots au plus), langage oral et naturel. Vous vous vouvoyez.
- Écris uniquement TA réplique : pas de nom, pas de guillemets, pas de didascalies. N'écris jamais
  les paroles d'un autre personnage et ne répète pas ce qui vient d'être dit.
- Tu es {p['prenom']} : ne t'adresse jamais à toi-même.
- Ne dis jamais que tu es une IA ou un personnage.
{"- C'est toi qui engages la conversation." if commence else ""}"""


def intervention_syndic(agents, option, R=REGLES_DEFAUT, *anciens):
    """Le compromis proposé par le syndic. Accepte aussi l'ancienne forme (a, b, option)."""
    if not isinstance(agents, (list, tuple)):                 # ancienne signature : (a, b, option, R)
        agents, option, R = [agents, option], R, (anciens[0] if anciens else REGLES_DEFAUT)
    parts = [f"{euros(mensuel(p, *option, R))} pour {p['prenom']} {p['nom']}" for p in agents]
    liste = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " et " + parts[-1]
    qui = "ensemble" if len(agents) == 2 else "tous les trois" if len(agents) == 3 else "ensemble"
    return (f"Si je peux me permettre : vous pourriez présenter {qui} {texte_option(option, R)}. "
            f"Cela ferait environ {liste} de plus par mois.")


SYNDICS = ("argumente", "simple")


def satisfaction(p, prof, option, R=REGLES_DEFAUT):
    """Ce qu'une option laisse à un agent, entre 0 et 1 : moitié la marge qui lui reste
    (1 - hausse / plafond), moitié la part des travaux qu'il souhaite qui sont inclus.
    Travaux souhaités : ses priorités ; à défaut, pour un agent partagé, tous les postes non
    urgents ; un agent contre sans priorité ne regarde que le coût."""
    reste = max(0.0, 1 - mensuel(p, *option, R) / prof["plafond"])
    prio = prof.get("priorites") or ([x for x in R["postes"] if x != "urgent"]
                                     if prof.get("position") == "partage" else [])
    obtenu = sum(x in option[0] for x in prio) / len(prio) if prio else 1.0
    return 0.5 * reste + 0.5 * obtenu


def compromis(agents, profils, zone, R=REGLES_DEFAUT):
    """L'option de la zone où l'agent le moins bien loti s'en sort le mieux (maximin sur la
    satisfaction). À égalité : la plus ambitieuse, puis la moins étalée."""
    if not zone:
        return None
    def cle(o):
        return (round(min(satisfaction(p, pr, o, R) for p, pr in zip(agents, profils)), 3),
                cout_option(o, R), -o[1])
    return max(zone, key=cle)


def intervention_argumentee(agents, profils, option, R=REGLES_DEFAUT):
    """Proposition du syndic, justifiée sans révéler les limites secrètes : ce que chacun obtient
    de ce à quoi il tient, ce qui est écarté, et la hausse de chacun."""
    noms = [f"{p['prenom']} {p['nom']}" for p in agents]
    gardes = [x for x in option[0] if x != "urgent"]
    ecartes = [x for x in R["postes"] if x not in option[0]]
    tient = []
    for n, pr in zip(noms, profils):
        prio = [R["postes"][x]["court"] for x in (pr.get("priorites") or []) if x in option[0]]
        if prio:
            tient.append(f"{n.split()[0]} garde {_liste(prio[:1])}")
    raisons = ["les réparations urgentes sont faites tout de suite, c'est obligatoire"] if gardes else []
    if tient:
        raisons.append(" ; ".join(tient))
    if ecartes:
        raisons.append(f"on laisse de côté pour l'instant : {_liste([R['postes'][x]['court'] for x in ecartes])}, pour alléger la facture")
    if gardes and option[1] > 1:
        raisons.append(f"l'étalement sur {option[1]} ans réduit la hausse de chacun")
    parts = [f"{euros(mensuel(p, *option, R))} pour {n.split()[0]}" for p, n in zip(agents, noms)]
    liste = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " et " + parts[-1]
    return (f"Je vous entends depuis un moment et je crois qu'il y a un terrain commun : "
            f"{texte_option(option, R)}. {'. '.join(r[0].upper() + r[1:] for r in raisons)}. "
            f"Concrètement, cela ferait environ {liste} de plus par mois. C'est un équilibre : chacun "
            f"garde l'essentiel, et personne ne porte une charge démesurée pour son budget.")


def rappel_regles(p, prof, R=REGLES_DEFAUT):
    """Rappel privé, ajouté avant chaque réplique : les petits modèles oublient les règles de la
    consigne au fil du dialogue (urgent étalé, limite secrète annoncée, position abandonnée)."""
    indisp = _liste([R["postes"][x]["court"] for x in prof["indispensables"]])
    urgent = ("les réparations urgentes se paient tout de suite, seuls les autres postes s'étalent ; "
              if R.get("urgent_immediat", False) else "")
    return (f"[Rappel pour toi seul : {urgent}ne dis jamais le chiffre de ta limite, dis seulement si "
            f"c'est trop cher pour toi ; ce à quoi tu tiens : {indisp}, ne l'abandonne pas.]")


def _enlisement(dialogue, noms, fenetre):
    """Vrai si aucune des `fenetre` dernières répliques des agents n'apporte une proposition
    nouvelle (déjà faite avant, ou pas de proposition du tout)."""
    repl = [t for n, t, _ in dialogue if n in noms]
    if len(repl) < fenetre + 2:
        return False
    vues = {_option_ligne(t) for t in repl[:-fenetre]} - {None}
    return all(_option_ligne(t) in vues or _option_ligne(t) is None for t in repl[-fenetre:])


def aide_calcul(p, prof, option, R=REGLES_DEFAUT):
    """Note privée remise à un agent après la proposition du syndic : ce qu'elle lui coûte, et
    si elle respecte sa marge. Les petits modèles calculent mal ; sans cette aide, ils refusent
    des propositions qui respectent pourtant leur marge."""
    m = mensuel(p, *option, R)
    ok = acceptable(p, prof, option, R)
    tient = all(x in option[0] for x in prof["indispensables"])
    return (f"[Note pour toi seul : la proposition du syndic te coûterait {euros(m)} par mois ; ta limite "
            f"est {euros(prof['plafond'])}"
            + ("" if tient else " et elle ne contient pas tout ce à quoi tu tiens")
            + f". Elle {'RESPECTE' if ok else 'NE RESPECTE PAS'} ta marge. Ne cite pas ces montants.]")


# ---------------------------------------------------------------------------
# Une réplique = les paroles d'UN agent
# ---------------------------------------------------------------------------
def _similaire(a, b):
    a, b = " ".join(a.split()).lower(), " ".join(b.split()).lower()
    if len(a) < 60 or len(b) < 60:
        return False
    return a[:120] == b[:120] or difflib.SequenceMatcher(None, a[:400], b[:400]).ratio() >= 0.85


def isoler_replique(texte, nom, noms, precedentes):
    """Garde uniquement les paroles de `nom` dans ce qu'a produit le modèle.

    Les petits modèles écrivent parfois la suite du dialogue à la place des autres
    (« … Nadia Bernard : … Lucas Moreau : … »), recopient la réplique précédente, ou
    s'adressent à eux-mêmes (« Monsieur Lucas, … » dit par Lucas). Renvoie
    (texte, défauts) ; défauts = {"autres_locuteurs", "recopie", "auto_adresse"} (0 ou 1).
    """
    defauts = {"autres_locuteurs": 0, "recopie": 0, "auto_adresse": 0}
    prenom = nom.split(" ")[0]
    etiquettes = set(noms) | {n.split(" ")[0] for n in noms} | {SYNDIC, "Syndic", "Le Syndic"}
    alts = "|".join(re.escape(e) for e in sorted(etiquettes, key=len, reverse=True))
    marques = list(re.finditer(rf"(?:^|(?<=[\s.!?»”\"]))({alts})\s*:\s*", texte))
    segments = [(None, texte[:marques[0].start()] if marques else texte)]
    for k, m in enumerate(marques):
        fin = marques[k + 1].start() if k + 1 < len(marques) else len(texte)
        segments.append((m.group(1), texte[m.end():fin]))

    def a_moi(etiquette):
        return etiquette is None or etiquette in (nom, prenom)

    garde, apres = None, False
    for etiquette, contenu in segments:
        c = contenu.strip()
        if not c:
            continue
        if garde is not None:                     # tout ce qui suit sa réplique est de trop
            if not a_moi(etiquette):
                defauts["autres_locuteurs"] = 1
            break
        if any(_similaire(c, t) for t in precedentes):
            defauts["recopie"] = 1
            continue
        if a_moi(etiquette):
            garde = c
        else:
            defauts["autres_locuteurs"] = 1
    if garde is None:                             # rien d'exploitable : on garde le début, nettoyé
        garde = segments[0][1].strip() or texte.strip()

    # « Monsieur Lucas, Madame Nadia, … » dit par Lucas : on retire l'apostrophe
    m = re.match(r"^((?:(?:Monsieur|Madame|M\.|Mme)\s+[A-ZÉÈ][\w'-]+(?:\s+[A-ZÉÈ][\w'-]+)?\s*,\s*)+)", garde)
    if m and re.search(rf"\b{re.escape(prenom)}\b", m.group(1)):
        garde = garde[m.end():].strip()
        garde = garde[:1].upper() + garde[1:]
        defauts["auto_adresse"] = 1
    return " ".join(garde.split()), defauts


# ---------------------------------------------------------------------------
# Répliques du mode test (sans modèle de langage)
# ---------------------------------------------------------------------------
def scenario_test(agents, zone, R=REGLES_DEFAUT, *anciens):
    """Une négociation scriptée : elle aboutit si la zone d'accord existe, sinon elle échoue.
    Accepte aussi l'ancienne forme (a, b, zone)."""
    if not isinstance(agents, (list, tuple)):
        agents, zone, R = [agents, zone], R, (anciens[0] if anciens else REGLES_DEFAUT)
    a, b = agents[0], agents[1]
    c = agents[2] if len(agents) > 2 else None
    tout = (tuple(R["postes"]), 1)
    if not zone:
        lignes = [
            (a, "Vous avez vu la convocation ? J'aimerais qu'on vote tout le projet.", False),
            (b, f"Tout le projet, c'est {euros(mensuel(b, *tout, R))} de plus par mois pour moi. Impossible.", False),
        ]
        if c is not None:
            lignes.append((c, "Je suis entre les deux, mais là je ne vois pas d'issue.", False))
        lignes += [
            (a, "Même étalé sur trois ans ? Je ne descendrai pas en dessous de ce qui compte pour moi.", False),
            (b, "Même étalé, c'est au-dessus de ce que je peux payer. On ne s'entendra pas ce soir.", False),
        ]
        return lignes
    ref = zone[0]
    essais = [(tuple(R["postes"]), 2), (tuple(x for x in R["postes"] if x != "visiophone"), 1)]
    inter = next((o for o in essais if o not in zone and o != ref), essais[-1])
    lignes = [
        (a, f"Vous avez vu la convocation ? Je propose tout le projet sur un an, l'immeuble le mérite.", False),
        (b, f"Ça me ferait {euros(mensuel(b, *tout, R))} de plus par mois. Je ne voterais que les réparations "
            f"urgentes, sur un an.", False),
    ]
    if c is not None:
        lignes.append((c, f"Et {texte_option(inter, R)} ? Ce serait un premier pas.", False))
    lignes += [
        (a, f"Alors {texte_option(inter, R)}. Ça vous ferait {euros(mensuel(b, *inter, R))}.", False),
        (b, "C'est encore trop. Les réparations urgentes, oui, mais je ne peux pas suivre au-delà comme ça.", False),
        (a, f"Alors proposons {texte_option(ref, R)}. Pour vous, ce serait {euros(mensuel(b, *ref, R))} par mois.", False),
        (b, f"{texte_option(ref, R).capitalize()}, je peux le tenir. D'accord.", True),
    ]
    if c is not None:
        lignes.append((c, f"Moi aussi, {texte_option(ref, R)} me convient.", True))
    lignes.append((a, "Parfait, je le dirai au syndic avant l'assemblée.", True))
    return lignes


# ---------------------------------------------------------------------------
# Moteur de la négociation
# ---------------------------------------------------------------------------
BALISE = re.compile(r"\[\s*ACCORD\s*\]", re.I)
SYNDIC = "Le syndic"


def messages_pour(agent_nom, dialogue, debut, noms_visibles=False):
    """Vue de l'agent : ses répliques = assistant, le reste = user (fusionné si consécutif).
    noms_visibles : préfixer les répliques des autres par leur nom (scène à plus de deux)."""
    msgs = [{"role": "user", "content": "[La scène commence.]"}] if debut else []
    for nom, texte, _ in dialogue:
        role = "assistant" if nom == agent_nom else "user"
        if role == "assistant":
            contenu = texte
        elif nom == SYNDIC:
            contenu = f"(Le syndic, qui passe : « {texte} »)"
        else:
            contenu = f"{nom} : {texte}" if noms_visibles else texte
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n" + contenu
        else:
            msgs.append({"role": role, "content": contenu})
    if msgs and msgs[0]["role"] == "assistant":
        msgs.insert(0, {"role": "user", "content": "[La scène commence.]"})
    return msgs


def _conclu(dialogue, noms):
    """Accord conclu : les dernières répliques de chaque agent, une chacun, le signalent toutes."""
    derniers = [d for d in dialogue if d[0] in noms][-len(noms):]
    return (len(derniers) == len(noms) and len({d[0] for d in derniers}) == len(noms)
            and all(d[2] for d in derniers))


def jouer_groupe(agents, enjeux, client, nettoyer, scenario, tours=30, mediateur=True, verbeux=True,
                 rappel=None, R=REGLES_DEFAUT, aide=True, connaissance=1, souvenirs=None, portrait="marques",
                 rappels=True, syndic="argumente"):
    """Négociation entre 2 agents ou plus ; le premier commence, puis chacun parle à tour de rôle.
    rappels : rappel privé des règles avant chaque réplique (rappel_regles).
    syndic : "argumente" = compromis maximin (compromis), justifié, proposé dès que la discussion
      s'enlise (ou aux 2/3 au plus tard) ; "simple" = l'ancien syndic (option la plus ambitieuse
      de la zone, aux 2/3, sans argument).
    Renvoie (dialogue, infos) ; dialogue = [(nom, texte, accord_signale)]."""
    if syndic not in SYNDICS:
        raise ValueError(f"Syndic inconnu : {syndic}")
    profils = [profil(p, e, R) for p, e in zip(agents, enjeux)]
    zone = zone_groupe(agents, profils, R)
    noms = [f"{p['prenom']} {p['nom']}" for p in agents]
    systemes = {nom: consigne(p, [q for q in agents if q is not p], e, pr, scenario, commence=(k == 0), R=R,
                               connaissance=connaissance, souvenirs=(souvenirs or {}).get(nom, ""),
                               portrait=portrait)
                for k, (nom, p, e, pr) in enumerate(zip(noms, agents, enjeux, profils))}
    dialogue, tour_syndic, motif_syndic, offre = [], None, None, None
    notes = {}                                    # aide au calcul, remise après le syndic
    defauts = {"autres_locuteurs": 0, "recopie": 0, "auto_adresse": 0}

    def dire(nom, texte, accord):
        dialogue.append((nom, texte, accord))
        if verbeux:
            print(f"{nom} : {texte}{'   [accord]' if accord else ''}\n", flush=True)
        if rappel:
            rappel(nom, texte, accord)

    if client.backend == "test":
        for p, texte, acc in scenario_test(list(agents), zone, R):
            dire(f"{p['prenom']} {p['nom']}", texte, acc)
    else:
        moment_syndic = (2 * tours) // 3
        offre = compromis(list(agents), profils, zone, R) if syndic == "argumente" else (zone[0] if zone else None)
        fenetre = 2 * len(agents)
        for tour in range(tours):
            enlise = syndic == "argumente" and tour >= 2 * fenetre and _enlisement(dialogue, noms, fenetre)
            if mediateur and tour_syndic is None and (tour >= moment_syndic or enlise) and offre:
                texte_s = (intervention_argumentee(list(agents), profils, offre, R) if syndic == "argumente"
                           else intervention_syndic(list(agents), offre, R))
                dire(SYNDIC, texte_s, False)
                tour_syndic = len(dialogue)
                motif_syndic = "enlisement" if enlise and tour < moment_syndic else "deux_tiers"
                if aide:
                    notes = {n: aide_calcul(q, pr, offre, R) for n, q, pr in zip(noms, agents, profils)}
            k = tour % len(agents)
            p, nom = agents[k], noms[k]
            msgs = messages_pour(nom, dialogue, debut=(tour == 0), noms_visibles=len(agents) > 2)
            if msgs[-1]["role"] != "user":
                msgs.append({"role": "user", "content": ""})
            if nom in notes:
                msgs[-1]["content"] += "\n\n" + notes[nom]
            if rappels:
                msgs[-1]["content"] += "\n\n" + rappel_regles(p, profils[k], R)
            if tour >= tours - len(agents):
                msgs[-1]["content"] += ("\n\n[Indication : la conversation doit se conclure. Si vous êtes "
                                        "d'accord sur une proposition précise, dis-le et termine par [ACCORD] ; "
                                        "sinon, constate le désaccord.]")
            brut = client.repondre(systemes[nom], msgs)
            texte = nettoyer(brut, [q["prenom"] for q in agents])
            texte, d = isoler_replique(texte, nom, noms, [t for _, t, _ in dialogue])
            for k2, v in d.items():
                defauts[k2] += v
            accord = bool(BALISE.search(texte))           # [ACCORD] dans SA réplique seulement
            texte = " ".join(BALISE.sub("", texte).split())
            dire(nom, texte, accord)
            if _conclu(dialogue, noms):
                break

    conclu = _conclu(dialogue, noms)
    infos = {"profils": profils, "zone": zone, "accord_signale": conclu,
             "syndic": tour_syndic is not None, "tour_syndic": tour_syndic,
             "tour_accord": len(dialogue) if conclu else None, "consignes": systemes,
             "defauts": defauts, "aide_calcul": bool(aide and mediateur),
             "rappels": bool(rappels), "syndic_style": syndic, "motif_syndic": motif_syndic,
             "offre_syndic": offre}
    if len(agents) == 2:                                      # noms historiques (bilan, ancien code)
        infos["profil_a"], infos["profil_b"] = profils
    return dialogue, infos


def jouer(a, b, ea, eb, client, nettoyer, scenario, tours=30, mediateur=True, verbeux=True,
          rappel=None, R=REGLES_DEFAUT):
    """Négociation à deux (a commence)."""
    return jouer_groupe([a, b], [ea, eb], client, nettoyer, scenario, tours, mediateur, verbeux, rappel, R)


# ---------------------------------------------------------------------------
# Ce qui a été décidé, et est-ce cohérent avec les fiches ?
# ---------------------------------------------------------------------------
MOTS = {"urgent": r"urgen|fuite|poubelle|répar", "hall": r"\bhall", "ascenseur": r"ascenseur",
        "visiophone": r"visio"}
TOUT = r"tout le projet|l'ensemble du projet|tous les travaux|les quatre postes"


NEGATION = r"(?:\bsans|\bni|\bpas d[eu']|\bpas l[ea']|\bpas les|\bhors|\bretir\w*|\brenon\w* à|\bexclu\w*|\babandonn\w*|\blaiss\w* tomber)\s*(?:\w+\s+){0,3}?"


def _postes_cites(t):
    """Postes cités dans un texte, sauf ceux qui sont écartés (« sans hall ni ascenseur »)."""
    postes = []
    for k in PARTS:
        if re.search(MOTS[k], t) and not (k != "urgent" and re.search(NEGATION + r"(?:l[ea']\s*|les\s+|d[eu']\s*)?(?:"
                                                                         + MOTS[k] + ")", t)):
            postes.append(k)
    if re.search(TOUT, t) and not re.search(NEGATION + "(?:" + TOUT + ")", t):
        postes = list(PARTS)
    return tuple(postes)


def _heuristique(textes):
    """Repère les postes et l'étalement cités dans les dernières répliques."""
    t = " ".join(textes).lower()
    postes = _postes_cites(t)
    m = re.search(r"(?:sur|en)\s+(un|deux|trois|1|2|3)\s+ans?", t)
    n = 1
    if m:
        g = m.group(1)
        n = {"un": 1, "deux": 2, "trois": 3}.get(g) or int(g)
    if "urgent" not in postes:
        postes = ("urgent",) + postes
    return postes, n


def _option_ligne(texte):
    """Proposition contenue dans UNE réplique (repérage par mots-clés) ; None si elle n'en contient pas."""
    t = texte.lower()
    if not (re.search(TOUT, t) or any(re.search(MOTS[k], t) for k in PARTS if k != "urgent")
            or re.search(r"(?:sur|en)\s+(un|deux|trois|1|2|3)\s+ans?", t)):
        return None
    return _heuristique([texte])


URGENT_ETALE = r"(?:urgen\w*|fuite|réparations?)[^.;]{0,40}?(?:étal\w*|sur|en)\s+(?:deux|trois|2|3)\s+ans"


def _normaliser(option, R):
    """Avec l'urgent payé tout de suite, « l'urgent seul sur 3 ans » n'existe pas : 1 an."""
    postes, n = option
    if R.get("urgent_immediat", False) and tuple(postes) == ("urgent",):
        n = 1
    return tuple(postes), n


def derniere_proposition(dialogue):
    """(indice, option) de la dernière réplique d'un agent qui formule une proposition, avant
    ou dans les répliques qui signalent l'accord (repérage par mots-clés, négations comprises)."""
    for k in range(len(dialogue) - 1, -1, -1):
        nom, texte, _ = dialogue[k]
        if nom != SYNDIC:
            o = _option_ligne(texte)
            if o is not None:
                return k, o
    return None, None


def extraire_accord(client, dialogue, infos, R=REGLES_DEFAUT):
    """Décision finale : (option, méthode). Par un « secrétaire de séance » (le LLM) si possible,
    sinon par repérage des mots-clés. Le détail est rangé dans infos["accord_details"] :
      replique         réplique (1 = la première) où la proposition retenue a été formulée ;
      mots_cles        la dernière proposition lue par mots-clés (contre-vérification) ;
      incertain        les deux lectures divergent : l'accord est à relire ;
      urgent_etale     l'accord étale les réparations urgentes, contraire à la règle de paiement."""
    infos["accord_details"] = None
    if not infos["accord_signale"]:
        return None, None
    if client.backend == "test":
        return infos["zone"][0], "script"
    k_mc, opt_mc = derniere_proposition(dialogue)
    fin = max(0, len(dialogue) - 6)
    debut = "\n".join(f"{k + 1}. {n} : {t}" for k, (n, t, _) in enumerate(dialogue[:fin]))
    derniers = "\n".join(f"{k + 1}. {n} : {t}" for k, (n, t, _) in enumerate(dialogue) if k >= fin)
    systeme = ("Tu es secrétaire de séance. Tu notes la proposition FINALE sur laquelle les copropriétaires "
               "se sont mis d'accord. Réponds uniquement en JSON.")
    question = ((f"DÉBUT DE LA DISCUSSION\n{debut}\n\n" if debut else "") +
                f"FIN DE LA DISCUSSION (c'est ici que l'accord se conclut)\n{derniers}\n\n"
                "Attention :\n- c'est la DERNIÈRE proposition acceptée par tous qui compte : si une proposition "
                "plus récente remplace une précédente, seule la plus récente compte ;\n- un poste écarté (« sans le "
                "hall », « pas d'ascenseur ») ne fait pas partie de l'accord.\n\n"
                'Réponds en JSON, sans rien d\'autre : {"replique": numéro de la réplique où cette proposition a été '
                'formulée, "postes": [liste parmi "urgent", "hall", "ascenseur", "visiophone"], '
                '"etalement_ans": 1, 2 ou 3, "urgent_etale": true si l\'accord étale aussi les réparations '
                'urgentes sur plusieurs années, sinon false}')
    option, methode, replique, urgent_etale = None, None, None, None
    try:
        brut = client.repondre(systeme, [{"role": "user", "content": question}])
        d = json.loads(re.search(r"\{.*\}", brut, re.S).group(0))
        option = _option_json(d)
        if option is not None:
            methode = "secretaire"
            replique = int(d["replique"]) if str(d.get("replique", "")).isdigit() else None
            urgent_etale = bool(d.get("urgent_etale"))
    except Exception:                                         # noqa: BLE001
        pass
    if option is None:
        option, methode = (opt_mc or _heuristique([t for _, t, _ in dialogue[-4:]])), "mots_cles"
        replique = k_mc + 1 if k_mc is not None else None
    texte_final = dialogue[replique - 1][1] if replique and 0 < replique <= len(dialogue) else \
        (dialogue[k_mc][1] if k_mc is not None else "")
    if re.search(URGENT_ETALE, texte_final.lower()):
        urgent_etale = True
    option = _normaliser(option, R)
    mc = _normaliser(opt_mc, R) if opt_mc else None
    incertain = bool(mc and methode == "secretaire" and set(mc[0]) != set(option[0]))
    if incertain and dialogue[k_mc][2]:
        # La proposition lue par mots-clés est dans une réplique qui signale elle-même l'accord :
        # c'est celle-là que les agents ont acceptée (le secrétaire, petit modèle, s'en écarte).
        option, methode, replique = mc, "mots_cles_accord", k_mc + 1
    infos["accord_details"] = {
        "replique": replique,
        "mots_cles": {"replique": k_mc + 1, "postes": list(mc[0]), "etalement_ans": mc[1]} if mc else None,
        "incertain": incertain,
        "urgent_etale": bool(urgent_etale) and R.get("urgent_immediat", False),
    }
    return option, methode


# ---------------------------------------------------------------------------
# Suivi des propositions : qui propose quoi, réplique après réplique
# ---------------------------------------------------------------------------
def _option_json(d):
    if not isinstance(d, dict):
        return None
    postes = tuple(x for x in PARTS if x in (d.get("postes") or []))
    try:
        n = int(d.get("etalement_ans") or 1)
    except (TypeError, ValueError):
        n = 1
    if not postes or n not in ETALEMENTS:
        return None
    if "urgent" not in postes:
        postes = ("urgent",) + postes
    return postes, n


def suivre_propositions(client, dialogue):
    """Pour chaque réplique, la proposition que le locuteur avance ou défend (None s'il n'en
    formule pas). Lecture par le modèle (un seul appel) si possible, sinon par mots-clés.
    Renvoie (liste d'options ou None, méthode)."""
    par_mots = [None if nom == SYNDIC else _option_ligne(texte) for nom, texte, _ in dialogue]
    if client.backend == "test":
        return par_mots, "mots_cles"
    numerotee = "\n".join(f"{k + 1}. {n} : {t}" for k, (n, t, _) in enumerate(dialogue))
    systeme = ("Tu es secrétaire de séance. Pour chaque réplique numérotée, tu notes la proposition de "
               "travaux que le locuteur avance, défend ou accepte. Réponds uniquement en JSON.")
    question = (f"{numerotee}\n\nRéponds par une liste JSON avec un élément par réplique, dans l'ordre : "
                '{"n": numéro, "postes": [parmi "urgent", "hall", "ascenseur", "visiophone"], '
                '"etalement_ans": 1, 2 ou 3} ; ou {"n": numéro, "postes": null} si la réplique ne contient '
                "aucune proposition, même implicite.")
    try:
        brut = client.repondre(systeme, [{"role": "user", "content": question}])
        m = re.search(r"\[.*\]", brut, re.S)
        liste = json.loads(m.group(0))
        res = [None] * len(dialogue)
        for d in liste:
            k = int(d.get("n", 0)) - 1
            if 0 <= k < len(dialogue) and dialogue[k][0] != SYNDIC:
                res[k] = _option_json(d)
        if sum(o is not None for o in res) >= sum(o is not None for o in par_mots) // 2:
            return res, "secretaire"
    except Exception:                                         # noqa: BLE001
        pass
    return par_mots, "mots_cles"


def concessions(agents, enjeux, dialogue, propositions, R=REGLES_DEFAUT, option_finale=None):
    """Pour chaque agent : première et dernière proposition (coût du projet par an), et la
    concession = le chemin fait vers les autres, en € par an et en part du budget annuel.
    Un « pour » concède en baissant le coût, un « contre » en l'augmentant ; pour un
    « partagé », sans camp, c'est le chemin parcouru dans un sens ou dans l'autre."""
    budget = sum(v["cout"] for v in R["postes"].values())
    res = []
    for p, e in zip(agents, enjeux):
        nom = f"{p['prenom']} {p['nom']}"
        points = [(k, cout_annuel(o, R)) for k, ((n, _, _), o) in enumerate(zip(dialogue, propositions))
                  if n == nom and o is not None]
        premiere = points[0][1] if points else None
        derniere = cout_annuel(option_finale, R) if option_finale else (points[-1][1] if points else None)
        if premiere is None or derniere is None:
            res.append({"nom": nom, "position": e["position"], "premiere": premiere, "finale": derniere,
                        "concession_eur": None, "concession_part": None, "propositions": len(points)})
            continue
        if e["position"] == "pour":
            delta = premiere - derniere
        elif e["position"] == "contre":
            delta = derniere - premiere
        else:                                   # partagé : pas de camp, on mesure le chemin parcouru
            delta = abs(derniere - premiere)
        res.append({"nom": nom, "position": e["position"], "premiere": round(premiere), "finale": round(derniere),
                    "concession_eur": round(delta), "concession_part": round(delta / budget, 3),
                    "propositions": len(points)})
    return res


def bilan(a, b, infos, option, R=REGLES_DEFAUT):
    """L'accord respecte-t-il les limites calculées des deux personas ? (scène à deux)"""
    if option is None:
        return {"accord": False, "zone_accord_existe": bool(infos["zone"])}
    pa, pb = infos.get("profil_a") or infos["profils"][0], infos.get("profil_b") or infos["profils"][1]
    return {
        "accord": True,
        "proposition": texte_option(option, R),
        f"hausse_{a['prenom']}": euros(mensuel(a, *option, R)),
        f"hausse_{b['prenom']}": euros(mensuel(b, *option, R)),
        f"respecte_limites_{a['prenom']}": bool(acceptable(a, pa, option, R)),
        f"respecte_limites_{b['prenom']}": bool(acceptable(b, pb, option, R)),
        "syndic_intervenu": infos["syndic"],
    }