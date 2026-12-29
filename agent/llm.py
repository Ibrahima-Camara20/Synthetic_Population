"""
Accès au modèle de langage
==========================

Trois façons d'appeler un LLM, choisies avec --backend :

  openai     toute API compatible OpenAI : OpenAI, Mistral, Groq, LM Studio,
             et Ollama en local (base_url http://localhost:11434/v1, pas de clé)
  anthropic  l'API Claude d'Anthropic
  ollama     Ollama en local, via son API native (réflexion des modèles Qwen3
             désactivée par défaut : beaucoup plus rapide)
  test       aucun modèle : des répliques construites à partir des fiches,
             pour tester toute la chaîne sans clé ni connexion

La clé se met dans la variable d'environnement LLM_API_KEY (ou OPENAI_API_KEY /
ANTHROPIC_API_KEY). Aucune bibliothèque externe n'est nécessaire.
"""

import json
import os
import re
import sys
import time
import urllib.request


class ErreurLLM(RuntimeError):
    pass


# Sans User-Agent, urllib s'annonce « Python-urllib/3.x » et Cloudflare rejette la requête
# avant même de la transmettre (erreur 1010). On se présente donc honnêtement — même
# correction que dans voix.py.
UA = "labo-agents-ter/1.0 (projet universitaire)"

# Les offres gratuites limitent le débit (Groq : 8 000 jetons par minute). Une suite d'appels
# lancés l'un derrière l'autre épuise le quota en deux requêtes et toutes les suivantes
# échouent en 429. On attend le délai annoncé par le serveur plutôt que d'abandonner.
MAX_REESSAIS = 6

# Un modèle à raisonnement part parfois en boucle et consomme tout son budget avant d'écrire
# sa réponse : le serveur renvoie alors un contenu vide, avec finish_reason « length ». Ce
# n'est pas déterministe — la même scène passe au coup suivant. On réessaie plutôt que
# d'agrandir le budget, qui ne corrige rien et coûte à chaque appel.
MAX_VIDES = 3


def _message_vide(raison, budget):
    if raison == "length":
        return (f"réponse vide après {MAX_VIDES} reprises : le modèle épuise ses {budget} "
                "jetons en réflexion avant d'écrire. Augmentez JUGE_MAX_TOKENS, ou prenez "
                "un modèle qui raisonne moins.")
    return f"réponse vide après {MAX_VIDES} reprises (finish_reason={raison})."


def _attente_429(entete, texte, essai):
    """Combien de temps attendre avant de réessayer, d'après la réponse du serveur."""
    secondes = None
    if entete:                                    # en-tête Retry-After, en secondes
        try:
            secondes = float(entete)
        except ValueError:
            secondes = None
    if secondes is None:                          # sinon le délai est dans le message
        m = re.search(r"try again in ([0-9.]+)\s*(ms|s)\b", texte)
        if m:
            secondes = float(m.group(1)) / (1000 if m.group(2) == "ms" else 1)
    if secondes is None:
        secondes = 5.0
    # Le délai annoncé suppose qu'on soit seul à consommer le quota. On ajoute une marge
    # croissante : sans elle, plusieurs appels repartent ensemble et se bloquent de nouveau.
    return min(90.0, secondes + 3.0 * (essai + 1))


def _post(url, entetes, corps, delai=600, reessais=MAX_REESSAIS):
    req = urllib.request.Request(url, data=json.dumps(corps).encode("utf-8"),
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": UA, **entetes})
    for essai in range(reessais + 1):
        try:
            with urllib.request.urlopen(req, timeout=delai) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            texte = e.read().decode("utf-8", "replace")[:500]
            if e.code == 429 and essai < reessais:
                attente = _attente_429(e.headers.get("Retry-After"), texte, essai)
                print(f"        limite de débit atteinte, reprise dans {attente:.0f} s "
                      f"(essai {essai + 1}/{reessais})", file=sys.stderr, flush=True)
                time.sleep(attente)
                continue
            raise ErreurLLM(f"{e.code} {e.reason} : {texte}")
        except urllib.error.URLError as e:
            if isinstance(e.reason, TimeoutError):
                raise ErreurLLM(f"le modèle n'a pas répondu en {delai // 60} minutes : "
                                "essayez --sans-reflexion ou --tours 6")
            raise ErreurLLM(f"connexion impossible à {url} : {e.reason}")
        except TimeoutError:
            raise ErreurLLM(f"le modèle n'a pas répondu en {delai // 60} minutes : "
                            "essayez --sans-reflexion ou --tours 6")
    raise ErreurLLM(f"limite de débit toujours atteinte après {reessais} reprises : "
                    "espacez les appels (--pause) ou réduisez le lot")


class ClientLLM:
    def __init__(self, backend="openai", modele=None, base_url=None, temperature=0.9,
                 max_tokens=200, sans_reflexion=False, cle=None):
        """cle : clé (ou jeton de relais) à utiliser au lieu de la variable d'environnement."""
        self.backend = backend
        self.modele = modele
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.sans_reflexion = sans_reflexion
        if backend == "openai":
            self.base_url = (base_url or os.environ.get("LLM_BASE_URL")
                             or "https://api.openai.com/v1").rstrip("/")
            self.cle = cle or os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
            if not modele:
                raise ErreurLLM("indiquez --modele (ex. gpt-4o-mini, mistral-small-latest, llama3.1)")
        elif backend == "anthropic":
            self.base_url = (base_url or "https://api.anthropic.com/v1").rstrip("/")
            self.cle = os.environ.get("LLM_API_KEY") or os.environ.get("ANTHROPIC_API_KEY") or ""
            if not self.cle:
                raise ErreurLLM("clé manquante : définissez ANTHROPIC_API_KEY")
            if not modele:
                raise ErreurLLM("indiquez --modele (ex. claude-sonnet-5-5)")
        elif backend == "ollama":
            self.base_url = (base_url or "http://localhost:11434").rstrip("/")
            if self.base_url.endswith("/v1"):
                self.base_url = self.base_url[:-3]
            if not modele:
                raise ErreurLLM("indiquez --modele (le nom exact affiché par « ollama list »)")
        elif backend != "test":
            raise ErreurLLM(f"backend inconnu : {backend}")

    def repondre(self, systeme, messages):
        """systeme : consigne du rôle ; messages : [{'role': 'user'|'assistant', 'content': ...}]"""
        if self.backend == "openai":
            entetes = {"Authorization": f"Bearer {self.cle}"} if self.cle else {}
            if self.sans_reflexion:
                systeme += "\n/no_think"        # interrupteur reconnu par les modèles Qwen3
            corps = {"model": self.modele, "temperature": self.temperature,
                     "max_tokens": self.max_tokens,
                     "messages": [{"role": "system", "content": systeme}] + messages}
            if self.sans_reflexion and ":11434" in self.base_url:
                corps["think"] = False           # option d'Ollama, ignorée si non reconnue
            for essai in range(MAX_VIDES):
                r = _post(f"{self.base_url}/chat/completions", entetes, corps)
                choix = r["choices"][0]
                contenu = choix["message"].get("content") or ""
                # Modèles qui « réfléchissent » (Qwen3, DeepSeek-R1…) : on retire la réflexion
                contenu = re.sub(r"<think>.*?(</think>|$)", "", contenu, flags=re.S).strip()
                if contenu:
                    return contenu
                raison = choix.get("finish_reason")
                if essai + 1 < MAX_VIDES:
                    print(f"        réponse vide (finish_reason={raison}), reprise "
                          f"{essai + 1}/{MAX_VIDES - 1}", file=sys.stderr, flush=True)
            raise ErreurLLM(_message_vide(raison, self.max_tokens))
        if self.backend == "anthropic":
            entetes = {"x-api-key": self.cle, "anthropic-version": "2023-06-01"}
            corps = {"model": self.modele, "temperature": self.temperature,
                     "max_tokens": self.max_tokens, "system": systeme, "messages": messages}
            r = _post(f"{self.base_url}/messages", entetes, corps)
            return "".join(b.get("text", "") for b in r["content"])
        if self.backend == "ollama":
            corps = {"model": self.modele, "stream": False,
                     "think": False,              # pas de réflexion : réponse directe
                     "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
                     "messages": [{"role": "system", "content": systeme}] + messages}
            for essai in range(MAX_VIDES):
                try:
                    r = _post(f"{self.base_url}/api/chat", {}, corps)
                except ErreurLLM as e:
                    if "think" in str(e).lower():  # modèle sans mode réflexion : on retire l'option
                        corps.pop("think", None)
                        r = _post(f"{self.base_url}/api/chat", {}, corps)
                    else:
                        raise
                contenu = re.sub(r"<think>.*?(</think>|$)", "", r["message"].get("content") or "",
                                 flags=re.S).strip()
                if contenu:
                    return contenu
                if essai + 1 < MAX_VIDES:
                    print(f"        réponse vide, reprise {essai + 1}/{MAX_VIDES - 1}",
                          file=sys.stderr, flush=True)
            raise ErreurLLM(_message_vide(r.get("done_reason"), self.max_tokens))
        raise ErreurLLM("le backend 'test' est géré par le moteur de scène")