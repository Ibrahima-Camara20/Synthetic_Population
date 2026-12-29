/**
 * Relais de juge — Cloudflare Worker
 * ==================================
 *
 * Même principe que voix-relais/ : le labo n'appelle pas Groq directement, il
 * appelle ce relais, qui ajoute la clé et transmet. La clé reste chez
 * Cloudflare, le dépôt peut rester public.
 *
 *   labo ──(jeton)──> relais ──(clé Groq)──> api.groq.com
 *
 * Rien à changer dans llm.py : il envoie déjà « Authorization: Bearer <clé> ».
 * Le jeton partagé prend simplement la place de la clé.
 *
 *   backend_juge   = openai
 *   base_url_juge  = https://juge-labo.ton-pseudo.workers.dev/v1
 *   modele_juge    = openai/gpt-oss-120b
 *   LLM_API_KEY    = le jeton partagé (pas la clé Groq)
 *
 * Quatre garde-fous, parce que l'URL du relais est publique :
 *   1. un jeton partagé, que l'on change en une minute ;
 *   2. une liste blanche de modèles — le relais ne sert qu'au juge ;
 *   3. une taille maximale de requête ;
 *   4. un plafond de tokens par jour (si l'espace KV est configuré).
 *
 * Déploiement : voir LISEZMOI.md (identique à celui du relais de voix).
 */

const AMONT = "https://api.groq.com/openai/v1/chat/completions";
// Le juge, et rien d'autre. Deux familles : mesurer l'accord entre juges n'a de sens
// qu'avec un second modèle d'une autre lignée — deux variantes d'une même famille
// partagent leurs angles morts et s'accordent pour de mauvaises raisons.
// Les noms changent : Groq retire des modèles tous les deux ou trois mois. La liste
// autorisée en contient donc plusieurs, de familles différentes ; /modeles dit lesquels
// existent encore sur ce compte. Les agents tournant sur Qwen, le second juge le plus
// indépendant est d'une troisième famille — ni OpenAI, ni Qwen.
const MODELES = [
  "openai/gpt-oss-120b",         // juge principal
  "openai/gpt-oss-20b",
  "minimaxai/minimax-m2.7",      // second juge : troisième famille
  "qwen/qwen3.8-27b",
  "meta-models/muse-spark-open",
  "llama-3.3-70b-versatile",     // sans doute retiré ; laissé au cas où
];
const MAX_CARACTERES = 60000;        // une transcription de scène tient largement dedans
const MAX_SORTIE = 4000;             // large : les petits modeles raisonnent longuement
const PLAFOND_JOUR = 400000;         // tokens par jour, tous usages confondus
const UA = "labo-agents-ter/1.0 (projet universitaire)";
const VERSION = "1.3";

const json = (objet, statut = 200) =>
  new Response(JSON.stringify(objet), {
    status: statut,
    headers: { "Content-Type": "application/json; charset=utf-8", "X-Relais-Version": VERSION },
  });

/** Comparaison à durée constante : ne renseigne pas sur le nombre de caractères justes. */
function memeJeton(recu, attendu) {
  if (typeof recu !== "string" || typeof attendu !== "string") return false;
  if (recu.length !== attendu.length) return false;
  let ecart = 0;
  for (let i = 0; i < recu.length; i++) ecart |= recu.charCodeAt(i) ^ attendu.charCodeAt(i);
  return ecart === 0;
}

/** Le jeton arrive dans l'en-tête Authorization, comme une clé d'API. */
function jetonRecu(requete) {
  const h = requete.headers.get("authorization") || "";
  return h.startsWith("Bearer ") ? h.slice(7).trim() : requete.headers.get("x-labo-jeton");
}

const jetonValide = (requete, env) =>
  Boolean(env.JETON) && memeJeton(jetonRecu(requete), env.JETON);

/**
 * Compteur de tokens du jour. Renvoie le solde restant, -1 si aucun plafond
 * n'est configuré, ou null si le plafond est déjà atteint.
 * (Le compteur KV est à cohérence différée : il peut être dépassé de peu.)
 */
async function solde(env) {
  if (!env.COMPTEUR) return -1;
  const cle = "jour:" + new Date().toISOString().slice(0, 10);
  const deja = parseInt((await env.COMPTEUR.get(cle)) || "0", 10) || 0;
  return deja >= PLAFOND_JOUR ? null : PLAFOND_JOUR - deja;
}

/** Ajoute au compteur ce que la requête a réellement consommé (connu après coup). */
async function consommer(env, tokens) {
  if (!env.COMPTEUR || !tokens) return;
  const cle = "jour:" + new Date().toISOString().slice(0, 10);
  const deja = parseInt((await env.COMPTEUR.get(cle)) || "0", 10) || 0;
  await env.COMPTEUR.put(cle, String(deja + tokens), { expirationTtl: 172800 });
}

export default {
  async fetch(requete, env, ctx) {
    const url = new URL(requete.url);

    // Vérifier que le relais tourne, sans consommer de quota.
    if (url.pathname === "/sante") {
      return json({
        ok: true,
        relais: "en ligne",
        version: VERSION,
        jeton_reconnu: jetonValide(requete, env),
        cle_configuree: Boolean(env.GROQ_API_KEY),
        modeles: MODELES,
        plafond_jour: env.COMPTEUR ? PLAFOND_JOUR : null,
        reste_aujourdhui: env.COMPTEUR ? await solde(env) : null,
      });
    }

    // Quels modèles existent réellement sur ce compte, d'après Groq lui-même.
    // La documentation et les listes publiques retardent : celle-ci fait foi.
    if (url.pathname === "/modeles") {
      if (url.searchParams.get("jeton") !== env.JETON) {
        return json({ erreur: "Ajoutez ?jeton=... à l'adresse, avec le jeton du relais." }, 401);
      }
      const r = await fetch("https://api.groq.com/openai/v1/models", {
        headers: { Authorization: `Bearer ${env.GROQ_API_KEY}`, "User-Agent": UA },
      });
      if (!r.ok) {
        return json({ code: r.status, erreur: (await r.text()).slice(0, 300) }, r.status);
      }
      const amont = ((await r.json()).data || []).map((m) => m.id).sort();
      return json({
        version: VERSION,
        chez_groq: amont,
        autorises_par_ce_relais: MODELES,
        // L'intersection : ce qu'on peut réellement demander au juge aujourd'hui.
        utilisables: MODELES.filter((m) => amont.includes(m)),
        morts: MODELES.filter((m) => !amont.includes(m)),
      });
    }

    // Essai réel, lançable depuis un navigateur. Coûte quelques tokens.
    if (url.pathname === "/essai") {
      if (url.searchParams.get("jeton") !== env.JETON) {
        return json({ erreur: "Ajoutez ?jeton=... à l'adresse, avec le jeton du relais." }, 401);
      }
      const r = await fetch(AMONT, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.GROQ_API_KEY}`,
          "Content-Type": "application/json",
          "User-Agent": UA,
        },
        body: JSON.stringify({
          model: MODELES[0],
          messages: [{ role: "user", content: "Réponds exactement : OK" }],
          max_tokens: 10,
        }),
      });
      const type = r.headers.get("content-type") || "";
      const debut = (await r.text()).slice(0, 300);
      return json({
        version: VERSION,
        code: r.status,
        verdict: r.ok ? "Le juge répond depuis le relais."
          : type.includes("html") ? "Requête bloquée avant l'API : protection réseau, la clé n'est pas en cause."
          : "Groq refuse la requête : voir le début de la réponse.",
        debut_de_reponse: debut,
      });
    }

    // La seule route utile : les complétions de chat.
    if (url.pathname !== "/v1/chat/completions") return json({ erreur: "Chemin inconnu." }, 404);
    if (requete.method !== "POST") return json({ erreur: "Seul POST est accepté." }, 405);
    if (!jetonValide(requete, env)) return json({ erreur: "Jeton absent ou invalide." }, 401);
    if (!env.GROQ_API_KEY) {
      return json({ erreur: "Le relais n'a pas de clé Groq (secret GROQ_API_KEY)." }, 500);
    }

    const brut = await requete.text();
    if (brut.length > MAX_CARACTERES) {
      return json({ erreur: `Requête trop longue : ${brut.length} caractères, maximum ${MAX_CARACTERES}.` }, 413);
    }
    let corps;
    try {
      corps = JSON.parse(brut);
    } catch {
      return json({ erreur: "Corps de requête illisible (JSON attendu)." }, 400);
    }
    if (!MODELES.includes(corps.model)) {
      return json({ erreur: `Modèle non autorisé par ce relais. Au choix : ${MODELES.join(", ")}.` }, 403);
    }
    if (corps.stream) {
      return json({ erreur: "Ce relais ne diffuse pas en flux : retirez stream." }, 400);
    }
    const reste = await solde(env);
    if (reste === null) {
      return json({ erreur: `Plafond atteint (${PLAFOND_JOUR} tokens par jour). Réessayez demain.` }, 429);
    }
    corps.max_tokens = Math.min(corps.max_tokens || MAX_SORTIE, MAX_SORTIE);

    const reponse = await fetch(AMONT, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GROQ_API_KEY}`,
        "Content-Type": "application/json",
        "User-Agent": UA,
      },
      body: JSON.stringify(corps),
    });

    const texte = await reponse.text();
    if (!reponse.ok) {
      const type = reponse.headers.get("content-type") || "";
      // Une page HTML signifie que la requête a été arrêtée avant l'API elle-même.
      if (!type.includes("json")) {
        return json({ erreur: `Groq a refusé la requête avant l'API (code ${reponse.status}). `
                              + "Ce n'est pas un problème de clé : une protection l'a arrêtée." },
                     reponse.status);
      }
      return new Response(texte, {
        status: reponse.status,
        headers: { "Content-Type": "application/json; charset=utf-8", "X-Relais-Version": VERSION },
      });
    }

    // On ne connaît le coût qu'après coup : on l'ajoute au compteur sans retarder la réponse.
    try {
      const u = JSON.parse(texte).usage;
      if (u?.total_tokens) ctx.waitUntil(consommer(env, u.total_tokens));
    } catch { /* usage absent : on ne compte rien */ }

    return new Response(texte, {
      status: 200,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "X-Relais-Reste": String(reste),
        "X-Relais-Version": VERSION,
      },
    });
  },
};