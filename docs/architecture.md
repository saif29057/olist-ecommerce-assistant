# Architecture détaillée

## 1. Flux d'une question

0. **contextualize** : si la conversation a un historique, le petit modèle réécrit la question de suivi en question autonome (« Et en 2018 ? » → « Combien de commandes ont été passées en 2018 ? »). Sans historique, aucun appel LLM. L'historique est conservé par le **checkpointer** LangGraph (`InMemorySaver`), une conversation par `thread_id` (CLI, onglet Streamlit).
1. **router** : décide `sql`, `docs`, `both` ou `general`.
   - `ROUTER=llm` : petit modèle rapide (`LLM_FAST_MODEL`) avec un prompt zero-shot qui renvoie du JSON ; en cas d'échec → classifieur → mots-clés.
   - `ROUTER=classifier` : TF-IDF (mots + n-grammes de caractères) + régression logistique, entraîné sur `eval/datasets/router_train.jsonl` (< 1 s, ~7 ms par question).
   - `ROUTER=keyword` : expressions régulières (baseline).
2. **retrieve_docs** (`docs`, `both`) : `search_policies` renvoie les k=4 passages les plus pertinents avec leurs métadonnées, à partir de la question reformulée.
3. **generate_sql** (`sql`, `both`) : le grand modèle reçoit le schéma documenté (`explain_schema`), **3 exemples question/SQL** choisis dynamiquement (TF-IDF) parmi 20 paires vérifiées (`db/sql_examples.jsonl`, aucune n'est une question du benchmark), l'historique, et pour `both` les **règles métier récupérées** (ce qui lui permet d'utiliser le seuil « plus de 7 jours » dans la requête).
4. **execute_sql** : `run_sql` en lecture seule. En cas d'erreur, l'erreur est renvoyée au modèle qui corrige la requête (jusqu'à 3 tentatives).
5. **synthesize** : réponse générée uniquement à partir du CONTEXTE (résultats SQL + passages). Le modèle doit citer `[POL-XXX-000 §n]`. Les citations sont **vérifiées** : celles qui ne correspondent à aucun passage récupéré sont signalées comme invalides (affichées dans l'UI et comptées dans le benchmark).

## 2. RAG

| Élément | Choix | Raison |
|---|---|---|
| Format source | Markdown + front matter YAML | lisible, versionnable dans Git, métadonnées explicites |
| Métadonnées | `doc_id`, `title`, `category`, `version`, `effective_date`, `owner`, `tags`, `source`, `section`, `chunk_id`, `citation` | filtrage (catégorie, document), citations précises, traçabilité de la version en vigueur |
| Découpage | une section numérotée = un chunk (`MarkdownHeaderTextSplitter`), re-découpage > 1200 caractères | une citation pointe vers un article précis ; les sections sont courtes et autonomes |
| Enrichissement | titre du document + titre de section préfixés au texte | améliore la récupération lexicale et dense |
| Lexical | BM25 avec normalisation des accents, mots vides FR/EN, racinisation Snowball FR | robuste sur les termes métier (boleto, voucher, R$) |
| Caractères | TF-IDF n-grammes de caractères 3-5 | tolérant aux variantes morphologiques et fautes |
| Dense | `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers), cache `.npy` | sémantique multilingue FR/EN/PT |
| Fusion | Reciprocal Rank Fusion (k=60) | sans calibration de scores ; repli automatique BM25 + TF-IDF si le modèle dense est indisponible |
| Re-ranking (défaut) | cross-encoder multilingue `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` sur les 15 meilleurs candidats BM25 | meilleur benchmark (Recall@1 0,875, MRR 0,944) ; repli sur le premier étage si le modèle est indisponible |

## 3. Sécurité de `run_sql`

Défense en profondeur :
1. connexion SQLite `file:...?mode=ro` (le moteur refuse toute écriture) ;
2. autorisateur SQLite : seules les actions READ / SELECT / FUNCTION / RECURSIVE sont permises (bloque `ATTACH`, `PRAGMA`…);
3. contrôle lexical : une seule instruction, commençant par `SELECT` ou `WITH`, sans mot-clé interdit hors chaînes ;
4. timeout (gestionnaire de progression, 10 s par défaut) ;
5. limite de lignes (200 par défaut, 1000 max via MCP).

Conforme à la politique interne POL-PRV-007 §6 (accès en lecture seule des outils IA).

## 4. MCP

`mcp_server.py` utilise `FastMCP` (SDK officiel `mcp`). Les mêmes fonctions Python servent :
- à l'agent en mode direct (`TOOL_BACKEND=direct`) ;
- à l'agent via MCP (`TOOL_BACKEND=mcp`) : `MCPBackend` lance le serveur en sous-processus stdio et garde **une session persistante** dans une boucle asyncio dédiée (une seule tâche ouvre et ferme la session, contrainte d'anyio) ;
- à tout client MCP externe (Claude Desktop, MCP Inspector…).

Point d'attention : sur le transport stdio, **rien ne doit être écrit sur stdout** ; les logs passent par `logging` (stderr).

## 5. Deux styles d'agent

| | Workflow LangGraph | Agent ReAct (`create_agent`) |
|---|---|---|
| Contrôle | graphe explicite, déterministe | le LLM choisit ses outils et leur ordre |
| Coût | 2-3 appels LLM | variable (souvent 3-6) |
| Traçabilité | trace par nœud, citations vérifiées | liste des appels d'outils |
| Robustesse | auto-correction SQL bornée | dépend du modèle |

Le workflow est le mode par défaut ; l'agent ReAct sert de comparaison et démontre le tool calling natif.

## 6. Exécution et exploitation

- **Streaming** : `OlistAgent.stream()` renvoie les mises à jour nœud par nœud (`stream_mode="updates"`) ; l'interface les affiche en direct dans un `st.status`.
- **Cache LLM** : `SQLiteCache` de LangChain (`data/llm_cache.sqlite`, désactivable avec `LLM_CACHE=0`). Une question déjà posée ne consomme plus de quota ; les benchmarks le désactivent par défaut.
- **CI** : GitHub Actions (ruff, construction de la base, tests, benchmarks hors ligne) à chaque push.
- **Docker** : `docker compose up` construit la base et entraîne le routeur au premier démarrage ; profil `mcp` pour le serveur MCP en HTTP.
