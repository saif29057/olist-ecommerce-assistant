# 🛒 E-commerce Data & Policy Assistant (Olist)

[![CI](https://github.com/saif29057/olist-ecommerce-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/saif29057/olist-ecommerce-assistant/actions/workflows/ci.yml)

Projet de fin de cours **AI Engineering** — Saif & Yosri.

Assistant conversationnel qui répond aux questions métier d'une marketplace e-commerce en combinant :

- une **base de données** (jeu de données public [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), ~100 000 commandes 2016-2018, chargé dans SQLite) interrogée en **Text-to-SQL** ;
- un corpus de **9 politiques métier** (retours, livraison, paiement, annulation, vendeurs, avis, LGPD, promotions, service client) interrogé en **RAG** (BM25 + re-ranking cross-encoder) avec métadonnées et **citations vérifiées** ;
- un **graphe LangGraph** qui reformule les questions de suivi (mémoire de conversation) puis envoie chaque question vers SQL, vers les documents, ou vers les deux ;
- un **serveur MCP** qui expose les outils `run_sql` (lecture seule), `search_policies` et `explain_schema` ;
- une suite de **benchmarks** (récupération, routage, Text-to-SQL, réponses de bout en bout) ;
- une **interface web Streamlit**, une **CI GitHub Actions** et une image **Docker**.

![Réponse à une question mixte : chiffre issu de la base, règle citée, requête SQL visible](docs/img/02_reponse_sql_politique.png)

| Exigence du cours | Où |
|---|---|
| RAG, métadonnées, citations, documentation | `policies/`, `src/olist_assistant/rag/`, citations `[POL-XXX-000 §n]` vérifiées dans `agent/graph.py` |
| Tool calling / MCP | `src/olist_assistant/mcp_server.py`, `tools.py` (backend MCP), `agent/react.py` (tool calling) |
| LangChain / LangGraph | `agent/graph.py` (StateGraph), `agent/react.py` (`create_agent`), splitters, `init_chat_model`, `langchain-mcp-adapters` |
| Benchmarking | `eval/` (Recall@k, MRR, nDCG, exactitude d'exécution SQL, fidélité LLM-juge, précision des citations) |
| Interface web | `app/streamlit_app.py` (étapes en direct, SQL, sources, mémoire de conversation) |
| (Optionnel) small model | routeur entraîné TF-IDF + régression logistique (`scripts/train_router.py`) |

---

## Architecture

```mermaid
flowchart LR
    U[Utilisateur<br/>Streamlit / CLI] --> C

    subgraph G[LangGraph + checkpointer mémoire]
        C[contextualize<br/>réécrit les relances]
        C --> R
        R{router<br/>LLM · classifieur · mots-clés}
        D[retrieve_docs]
        S[generate_sql]
        X[execute_sql]
        A[synthesize<br/>réponse + citations]
        R -- docs --> D
        R -- both --> D
        R -- sql --> S
        R -- general --> A
        D -- docs --> A
        D -- both --> S
        S --> X
        X -- erreur, ≤3 essais --> S
        X -- ok --> A
    end

    subgraph T[Outils - direct ou via MCP stdio]
        T1[run_sql<br/>lecture seule]
        T2[search_policies<br/>BM25 + re-ranking cross-encoder]
        T3[explain_schema]
    end

    D --> T2
    S --> T3
    S -. 3 exemples similaires .-> FS[[20 paires question/SQL vérifiées]]
    X --> T1
    T1 --> DB[(SQLite<br/>Olist)]
    T2 --> P[[policies/*.md<br/>+ métadonnées YAML]]
    A --> LLM[(LLM<br/>Groq par défaut)]
```

Détails : [`docs/architecture.md`](docs/architecture.md) · Rapport : [`docs/rapport_technique.md`](docs/rapport_technique.md)

---

## Installation

Prérequis : Python ≥ 3.10.

```bash
git clone <ce-dépôt> && cd olist-assistant
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env          # puis renseigner GROQ_API_KEY (gratuit : https://console.groq.com/keys)

python scripts/download_data.py                        # 9 fichiers CSV Olist -> data/raw/
PYTHONPATH=src python -m olist_assistant.db.loader     # -> data/olist.db (~170 Mo)
python scripts/train_router.py                         # routeur léger (optionnel, entraîné à la volée sinon)
```

Ou simplement `make setup` (Linux/macOS).

### Avec Docker

```bash
cp .env.example .env          # renseigner GROQ_API_KEY
docker compose up --build     # interface sur http://localhost:8501
docker compose --profile mcp up   # + serveur MCP HTTP sur http://localhost:8000/mcp
```

Au premier démarrage, le conteneur télécharge les données, construit `data/olist.db` et entraîne le routeur (volume `data/` conservé ensuite). L'image installe PyTorch en version CPU.

### Variables utiles (`.env`)

| Variable | Défaut | Rôle |
|---|---|---|
| `RETRIEVER` | `rerank_bm25` | `bm25`, `tfidf`, `dense`, `hybrid`, `hybrid_lexical`, `rerank`, `rerank_bm25` |
| `ROUTER` | `llm` | `llm`, `classifier`, `keyword` |
| `SQL_FEW_SHOT` | `3` | nombre d'exemples question/SQL injectés dans le prompt (0 = zero-shot) |
| `TOOL_BACKEND` | `direct` | `direct` ou `mcp` (l'agent passe par le serveur MCP) |
| `LLM_CACHE` | `1` | cache SQLite des réponses du LLM (`data/llm_cache.sqlite`) |

### Changer de fournisseur LLM

Tout passe par `init_chat_model` de LangChain ; il suffit de modifier `.env` et d'installer le paquet du fournisseur :

| Fournisseur | `.env` | Paquet |
|---|---|---|
| Groq (défaut) | `LLM_PROVIDER=groq` `LLM_MODEL=openai/gpt-oss-120b` `LLM_FAST_MODEL=openai/gpt-oss-20b` | `langchain-groq` |
| OpenAI | `LLM_PROVIDER=openai` `LLM_MODEL=gpt-4o-mini` | `langchain-openai` |
| Ollama (local) | `LLM_PROVIDER=ollama` `LLM_MODEL=qwen2.5:7b` | `langchain-ollama` |
| Gemini | `LLM_PROVIDER=google_genai` `LLM_MODEL=gemini-2.0-flash` | `langchain-google-genai` |

---

## Utilisation

### Interface web

```bash
streamlit run app/streamlit_app.py
```

- **Assistant** : chat avec **mémoire de conversation** (« Et en 2018 ? » est reformulé à partir de l'historique) ; les étapes du graphe s'affichent en direct ; pour chaque réponse : route choisie, requête SQL + tableau (+ graphique), sources citées avec version et date d'effet, trace du graphe (étapes et temps). Le bouton *Nouvelle conversation* repart de zéro.
  Deux modes : *Workflow LangGraph* (routeur) ou *Agent ReAct* (le LLM choisit lui-même ses outils). Les outils peuvent être appelés en direct ou **via le serveur MCP**.
- **Politiques** : liste des documents et de leurs métadonnées, recherche avec filtre par catégorie et choix du retriever.
- **Schéma** : documentation de la base + console SQL en lecture seule.
- **Benchmarks** : derniers résultats de `eval/results/`.

### Ligne de commande

```bash
PYTHONPATH=src python -m olist_assistant.cli "Combien de commandes ont plus de 7 jours de retard et que prévoit la politique ?" --trace
PYTHONPATH=src python -m olist_assistant.cli            # mode interactif, avec mémoire de conversation
```

| Question de suivi | Politiques et métadonnées |
|---|---|
| ![Question de suivi](docs/img/03_question_de_suivi.png) | ![Onglet Politiques](docs/img/04_politiques.png) |

### Serveur MCP

```bash
PYTHONPATH=src python -m olist_assistant.mcp_server                         # stdio
PYTHONPATH=src python -m olist_assistant.mcp_server --transport streamable-http
npx @modelcontextprotocol/inspector python -m olist_assistant.mcp_server   # inspecteur MCP
```

| Outil | Description |
|---|---|
| `run_sql(query, limit=200)` | Exécute **un seul** `SELECT` en lecture seule (connexion `mode=ro`, autorisateur SQLite, liste noire de mots-clés, timeout, limite de lignes). Renvoie du JSON. |
| `search_policies(query, k=4, category=None, doc_id=None)` | Recherche (BM25 + re-ranking) dans les politiques ; chaque passage porte sa citation, sa version et sa date d'effet. |
| `explain_schema(table=None, with_samples=False)` | Tables, colonnes, jointures et astuces SQLite. |
| ressource `policies://index` | Liste des politiques et de leurs métadonnées. |

Configuration pour un client MCP (Claude Desktop, etc.) : [`docs/mcp_client_config.json`](docs/mcp_client_config.json).
L'agent lui-même peut passer par MCP avec `TOOL_BACKEND=mcp` (via `langchain-mcp-adapters`).

---

## Benchmarks

```bash
make eval        # sans LLM : récupération + routeurs
make eval-llm    # avec LLM : routeur LLM, Text-to-SQL, réponses de bout en bout (clé API requise)
```

| Script | Jeu de données | Métriques |
|---|---|---|
| `eval/run_retrieval_eval.py` | 48 questions → 52 passages pertinents | Recall@1/3/5, Precision@k, Hit@k, MRR, nDCG@5, latence |
| `eval/run_router_eval.py` | 130 questions d'entraînement / 93 de test | Accuracy, macro-F1, matrice de confusion |
| `eval/run_sql_eval.py` | 32 questions + SQL de référence (easy/medium/hard) | Exactitude d'exécution, taux de SQL valide, auto-correction |
| `eval/run_answer_eval.py` | 15 questions de bout en bout | Bonne route, exactitude des faits, rappel/précision des citations, citations inventées, fidélité (LLM-juge 1-5), latence |

Récupération (sans LLM) :

| retriever | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|
| BM25 (stemming FR) | 0.594 | 0.781 | 0.927 | 0.734 | 0.776 |
| TF-IDF (n-grammes de caractères) | 0.625 | 0.885 | 0.938 | 0.770 | 0.803 |
| Dense multilingue (MiniLM-L12) | 0.615 | 0.865 | 0.906 | 0.765 | 0.791 |
| Hybride BM25 + TF-IDF (RRF, repli hors ligne) | 0.698 | 0.885 | 0.948 | 0.813 | 0.842 |
| Hybride BM25 + dense (RRF) | 0.729 | 0.917 | 0.969 | 0.854 | 0.878 |
| **BM25 + re-ranking cross-encoder (défaut, ~330 ms)** | **0.875** | **0.969** | 0.969 | **0.944** | **0.944** |
| Hybride BM25 + dense + re-ranking | 0.875 | 0.927 | **0.979** | 0.933 | 0.939 |

Le re-ranking (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, multilingue, sur les 15 meilleurs candidats) apporte le plus grand gain : Recall@1 de 0,59 à 0,88.

Routage :

| routeur | Accuracy | macro-F1 |
|---|---|---|
| mots-clés (baseline) | 0.570 | 0.643 |
| classifieur entraîné (~10 ms) | 0.892 | 0.860 |
| **LLM zero-shot `gpt-oss-20b`** (~6 s) | **0.968** | **0.935** |

Text-to-SQL et réponses de bout en bout (LLM via Groq ; bout en bout : génération et juge `gpt-oss-120b`, routeur classifieur) :

| Text-to-SQL (32 questions, exactitude d'exécution stricte) | zero-shot | 3 exemples dynamiques |
|---|---|---|
| `openai/gpt-oss-120b` | 0.875 | 0.844 |
| `qwen/qwen3.8-27b` | 0.875 | **0.969** |

100 % de SQL valide dans les 4 configurations. Chaque échec a été relu à la main ([`text2sql_review.md`](eval/results/text2sql_review.md)) : presque tous sont des ambiguïtés de la question (« clients » uniques ou non, statut `delivered`…), la seule vraie erreur (Qwen zero-shot, panier moyen par paiement) est corrigée par les exemples few-shot.

| benchmark de bout en bout (15 questions) | résultat |
|---|---|
| Réponses justes | 0.867 (13/15 ; les 2 écarts sont des lectures plus fines des politiques) |
| Fidélité (LLM-juge 1-5) | 5.00 |
| Rappel / précision des citations | 1.00 / 1.00 |
| Citations inventées | 0 % |

Les résultats complets et leur analyse sont dans [`eval/results/`](eval/results/) et dans le [rapport](docs/rapport_technique.md). Le palier gratuit de Groq est limité à 100 requêtes par jour et par modèle : les scripts acceptent `--sleep`, `--resume` et `--rescore`. Les benchmarks désactivent le cache LLM (sauf `--cache`) pour mesurer de vraies réponses.

---

## Tests

```bash
python -m pytest -q     # 43 tests, aucun appel LLM (modèles factices)
ruff check .
```

Couvre : sécurité SQL (écritures refusées), exemples few-shot, ingestion et métadonnées, retrievers et re-ranking, serveur MCP en stdio, graphe LangGraph (routes, auto-correction SQL, citations, mémoire, streaming), agent ReAct, métriques, interface Streamlit.

La **CI GitHub Actions** (`.github/workflows/ci.yml`) lance à chaque push : `ruff`, le téléchargement des données et la construction de la base, les tests, puis les benchmarks hors ligne (récupération et routage).

## Structure

```
policies/                 9 politiques Markdown + front matter YAML (doc_id, version, date, owner, tags)
src/olist_assistant/
  config.py               paramètres (.env) + fabrique LLM multi-fournisseurs
  db/                     chargement CSV -> SQLite, schéma documenté, run_sql / explain_schema, exemples few-shot
  rag/                    ingestion + découpage par section, retrievers BM25 / TF-IDF / dense / hybride / re-ranking
  agent/                  prompts, routeurs, graphe LangGraph (mémoire, streaming), agent ReAct
  tools.py                backends d'outils direct / MCP + outils LangChain
  mcp_server.py           serveur MCP (FastMCP)
  evaluation.py           métriques
  cli.py                  chat en ligne de commande
app/streamlit_app.py      interface web
eval/                     jeux de test, scripts de benchmark, résultats
scripts/                  téléchargement des données, entraînement du routeur
tests/                    tests pytest
docs/                     architecture, rapport technique, config MCP, captures d'écran
.github/workflows/ci.yml  intégration continue
Dockerfile, docker-compose.yml, scripts/docker-entrypoint.sh
```

## Données et licence

Jeu de données Olist : CC BY-NC-SA 4.0 (Kaggle `olistbr/brazilian-ecommerce`). Les politiques sont fictives et rédigées pour ce projet.
