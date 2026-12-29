/**
 * Relais de voix ElevenLabs — Cloudflare Worker
 * =============================================
 *
 * Le labo n'appelle plus ElevenLabs directement : il appelle ce relais, qui
 * ajoute la clé et transmet la demande. La clé est un secret Cloudflare, elle
 * n'est donc jamais dans le dépôt.
 *
 *   labo ──(jeton)──> relais ──(clé ElevenLabs)──> api.elevenlabs.io
 *
 * Trois garde-fous, parce que l'URL du relais est publique :
 *   1. un jeton partagé, que l'on change en une commande ;
 *   2. une longueur maximale par réplique ;
 *   3. un plafond de caractères par jour (si l'espace KV est configuré).
 *
 * Déploiement : voir LISEZMOI.md dans ce dossier.
 */

const MODELE = "eleven_multilingual_v2";   // le seul modèle que le relais accepte
const LONGUEUR_MAX = 800;                  // caractères par réplique
const PLAFOND_JOUR = 20000;                // caractères par jour, tous usages confondus
const UA = "labo-agents-ter/1.0 (projet universitaire)";
const VERSION = "1.2";                     // visible sur /sante : vérifie que le code déployé est le bon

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

const jetonValide = (requete, env) =>
  Boolean(env.JETON) && memeJeton(requete.headers.get("x-labo-jeton"), env.JETON);

/**
 * Décompte les caractères du jour. Renvoie le solde restant, -1 si aucun
 * plafond n'est configuré, ou null si le plafond est atteint.
 * (Le compteur KV est à cohérence différée : il peut être dépassé de peu.)
 */
async function consommer(env, caracteres) {
  if (!env.COMPTEUR) return -1;
  const cle = "jour:" + new Date().toISOString().slice(0, 10);
  const deja = parseInt((await env.COMPTEUR.get(cle)) || "0", 10) || 0;
  if (deja + caracteres > PLAFOND_JOUR) return null;
  await env.COMPTEUR.put(cle, String(deja + caracteres), { expirationTtl: 172800 });
  return PLAFOND_JOUR - deja - caracteres;
}

export default {
  async fetch(requete, env) {
    const url = new URL(requete.url);

    // Vérifier que le relais tourne, sans consommer de crédits.
    if (url.pathname === "/sante") {
      return json({
        ok: true,
        relais: "en ligne",
        version: VERSION,
        jeton_reconnu: jetonValide(requete, env),
        cle_configuree: Boolean(env.ELEVENLABS_API_KEY),
        plafond_jour: env.COMPTEUR ? PLAFOND_JOUR : null,
        longueur_max: LONGUEUR_MAX,
      });
    }

    // Diagnostic : interroge ElevenLabs sans produire d'audio, donc sans consommer de crédits.
    // ATTENTION : cette route appelle /v1/voices, qui demande la permission « voices_read ».
    // Une clé correctement restreinte à la synthèse ne l'a pas : un 401 « missing_permissions »
    // ici est NORMAL et ne veut pas dire que la clé est morte. Le vrai test est /essai.
    if (url.pathname === "/diagnostic") {
      if (url.searchParams.get("jeton") !== env.JETON) {
        return json({ erreur: "Ajoutez ?jeton=... à l'adresse, avec le jeton du relais." }, 401);
      }
      if (!env.ELEVENLABS_API_KEY) return json({ erreur: "Aucune clé ElevenLabs dans ce relais." }, 500);
      const r = await fetch("https://api.elevenlabs.io/v1/voices", {
        headers: { "xi-api-key": env.ELEVENLABS_API_KEY, Accept: "application/json", "User-Agent": UA },
      });
      const type = r.headers.get("content-type") || "";
      const debut = (await r.text()).slice(0, 300);
      return json({
        version: VERSION,
        code: r.status,
        type_de_reponse: type,
        verdict: r.ok ? "La clé fonctionne et ElevenLabs est joignable depuis le relais."
          : debut.includes("missing_permissions")
            ? "Normal pour une clé restreinte à la synthèse : cette route demande « voices_read ». Utilisez /essai."
          : type.includes("html") ? "Requête bloquée avant l'API : ce n'est pas la clé, c'est une protection réseau."
          : "ElevenLabs a répondu une erreur d'API : voir le début de la réponse ci-dessous.",
        cf_ray: r.headers.get("cf-ray"),
        debut_de_reponse: debut,
      });
    }

    // Essai réel de synthèse, lançable depuis un navigateur. Coûte quelques crédits
    // (trois caractères), mais teste exactement le chemin utilisé par le labo.
    if (url.pathname === "/essai") {
      if (url.searchParams.get("jeton") !== env.JETON) {
        return json({ erreur: "Ajoutez ?jeton=... à l'adresse." }, 401);
      }
      const voix = url.searchParams.get("voix");
      if (!voix) return json({ erreur: "Ajoutez &voix=... avec un identifiant pris dans agent/voix.json." }, 400);
      const r = await fetch(`https://api.elevenlabs.io/v1/text-to-speech/${voix}`, {
        method: "POST",
        headers: {
          "xi-api-key": env.ELEVENLABS_API_KEY,
          "Content-Type": "application/json",
          Accept: "audio/mpeg",
          "User-Agent": UA,
        },
        body: JSON.stringify({ text: "Oui", model_id: MODELE }),
      });
      const type = r.headers.get("content-type") || "";
      if (r.ok && type.includes("audio")) {
        return json({ version: VERSION, code: 200, verdict: "La synthèse vocale fonctionne depuis le relais." });
      }
      const debut = (await r.text()).slice(0, 300);
      return json({
        version: VERSION,
        code: r.status,
        type_de_reponse: type,
        verdict: debut.includes("payment")
            ? "Le compte ElevenLabs est bloqué par un paiement en attente : ni la clé ni le relais ne sont en cause."
          : type.includes("html")
            ? "Bloquée avant l'API : protection réseau, la clé n'est pas en cause."
          : "ElevenLabs refuse la synthèse : voir le début de la réponse.",
        cf_ray: r.headers.get("cf-ray"),
        debut_de_reponse: debut,
      }, 200);
    }

    const chemin = url.pathname.match(/^\/v1\/text-to-speech\/([A-Za-z0-9]+)$/);
    if (!chemin) return json({ erreur: "Chemin inconnu." }, 404);
    if (requete.method !== "POST") return json({ erreur: "Seul POST est accepté." }, 405);
    if (!jetonValide(requete, env)) return json({ erreur: "Jeton absent ou invalide." }, 401);
    if (!env.ELEVENLABS_API_KEY) {
      return json({ erreur: "Le relais n'a pas de clé ElevenLabs : wrangler secret put ELEVENLABS_API_KEY" }, 500);
    }

    let corps;
    try {
      corps = await requete.json();
    } catch {
      return json({ erreur: "Corps de requête illisible (JSON attendu)." }, 400);
    }
    const texte = typeof corps.text === "string" ? corps.text.trim() : "";
    if (!texte) return json({ erreur: "Texte vide." }, 400);
    if (texte.length > LONGUEUR_MAX) {
      return json({ erreur: `Texte trop long : ${texte.length} caractères, maximum ${LONGUEUR_MAX}.` }, 413);
    }

    const reste = await consommer(env, texte.length);
    if (reste === null) {
      return json({ erreur: `Plafond atteint (${PLAFOND_JOUR} caractères par jour). Réessayez demain.` }, 429);
    }

    const reponse = await fetch(`https://api.elevenlabs.io/v1/text-to-speech/${chemin[1]}`, {
      method: "POST",
      headers: {
        "xi-api-key": env.ELEVENLABS_API_KEY,
        "Content-Type": "application/json",
        Accept: "audio/mpeg",
        // Sans User-Agent, la protection anti-robot d'ElevenLabs renvoie une page
        // HTML 403 au lieu d'une réponse d'API. On se présente donc honnêtement.
        "User-Agent": UA,
      },
      // On impose le modèle : le relais ne sert qu'à lire des répliques.
      body: JSON.stringify({ text: texte, model_id: MODELE }),
    });

    if (!reponse.ok) {
      const texteErreur = await reponse.text();
      const type = reponse.headers.get("content-type") || "";
      // Une page HTML signifie que la requête a été arrêtée avant l'API elle-même
      // (protection anti-robot, maintenance). Inutile de la transmettre telle quelle.
      if (!type.includes("json")) {
        return json({
          erreur: `ElevenLabs a refusé la requête avant l'API (code ${reponse.status}). `
            + "Ce n'est pas un problème de clé : la demande a été arrêtée par une protection. "
            + (reponse.headers.get("cf-ray") ? `Référence : ${reponse.headers.get("cf-ray")}.` : ""),
        }, reponse.status);
      }
      // Vraie erreur d'API : le labo sait l'expliquer, on la transmet telle quelle.
      return new Response(texteErreur, {
        status: reponse.status,
        headers: { "Content-Type": "application/json; charset=utf-8", "X-Relais-Version": VERSION },
      });
    }
    return new Response(reponse.body, {
      status: 200,
      headers: {
        "Content-Type": "audio/mpeg",
        "X-Relais-Reste": String(reste),
        "X-Relais-Version": VERSION,
      },
    });
  },
};