# 🛒 E-commerce Data & Policy Assistant (Olist)

Projet de fin de cours **AI Engineering** — Saif & Yosri.

Assistant conversationnel qui répond aux questions métier d'une marketplace e-commerce en combinant :

- une **base de données** (jeu de données public [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), ~100 000 commandes 2016-2018, chargé dans SQLite) interrogée en **Text-to-SQL** ;
- un corpus de **9 politiques métier** (retours, livraison, paiement, annulation, vendeurs, avis, LGPD, promotions, service client) interrogé en **RAG** avec métadonnées et **citations** ;
- un **routeur LangGraph** qui envoie chaque question vers SQL, vers les documents, ou vers les deux ;
- un **serveur MCP** qui expose les outils `run_sql` (lecture seule), `search_policies` et `explain_schema` ;
- une suite de **benchmarks** (récupération, routage, Text-to-SQL, réponses de bout en bout) ;
- une **interface web Streamlit**.

| Exigence du cours | Où |
|---|---|
| RAG, métadonnées, citations, documentation | `policies/`, `src/olist_assistant/rag/`, citations `[POL-XXX-000 §n]` vérifiées dans `agent/graph.py` |
| Tool calling / MCP | `src/olist_assistant/mcp_server.py`, `tools.py` (backend MCP), `agent/react.py` (tool calling) |
| LangChain / LangGraph | `agent/graph.py` (StateGraph), `agent/react.py` (`create_agent`), splitters, `init_chat_model`, `langchain-mcp-adapters` |
| Benchmarking | `eval/` (Recall@k, MRR, nDCG, exactitude d'exécution SQL, fidélité LLM-juge, précision des citations) |
| Interface web | `app/streamlit_app.py` |
| (Optionnel) small model | routeur entraîné TF-IDF + régression logistique (`scripts/train_router.py`) |

---

## Architecture

```mermaid
flowchart LR
    U[Utilisateur<br/>Streamlit / CLI] --> G

    subgraph G[LangGraph]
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
        T2[search_policies<br/>BM25 + dense / TF-IDF, RRF]
        T3[explain_schema]
    end

    D --> T2
    S --> T3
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

- **Assistant** : chat avec historique ; pour chaque réponse : route choisie, requête SQL + tableau (+ graphique), sources citées avec version et date d'effet, trace du graphe (étapes et temps).
  Deux modes : *Workflow LangGraph* (routeur) ou *Agent ReAct* (le LLM choisit lui-même ses outils). Les outils peuvent être appelés en direct ou **via le serveur MCP**.
- **Politiques** : liste des documents et de leurs métadonnées, recherche avec filtre par catégorie et choix du retriever.
- **Schéma** : documentation de la base + console SQL en lecture seule.
- **Benchmarks** : derniers résultats de `eval/results/`.

### Ligne de commande

```bash
PYTHONPATH=src python -m olist_assistant.cli "Combien de commandes ont plus de 7 jours de retard et que prévoit la politique ?" --trace
PYTHONPATH=src python -m olist_assistant.cli            # mode interactif
```

### Serveur MCP

```bash
PYTHONPATH=src python -m olist_assistant.mcp_server                         # stdio
PYTHONPATH=src python -m olist_assistant.mcp_server --transport streamable-http
npx @modelcontextprotocol/inspector python -m olist_assistant.mcp_server   # inspecteur MCP
```

| Outil | Description |
|---|---|
| `run_sql(query, limit=200)` | Exécute **un seul** `SELECT` en lecture seule (connexion `mode=ro`, autorisateur SQLite, liste noire de mots-clés, timeout, limite de lignes). Renvoie du JSON. |
| `search_policies(query, k=4, category=None, doc_id=None)` | Recherche hybride dans les politiques ; chaque passage porte sa citation, sa version et sa date d'effet. |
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

Résultats actuels (sans LLM) :

| retriever | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|
| BM25 (stemming FR) | 0.594 | 0.781 | 0.927 | 0.734 | 0.776 |
| TF-IDF (n-grammes de caractères) | 0.625 | 0.885 | 0.938 | 0.770 | 0.803 |
| Dense multilingue (MiniLM-L12) | 0.615 | 0.865 | 0.906 | 0.765 | 0.791 |
| Hybride BM25 + TF-IDF (RRF, repli hors ligne) | 0.698 | 0.885 | 0.948 | 0.813 | 0.842 |
| **Hybride BM25 + dense (RRF, défaut)** | **0.729** | **0.917** | **0.969** | **0.854** | **0.878** |

| routeur | Accuracy | macro-F1 |
|---|---|---|
| mots-clés (baseline) | 0.570 | 0.643 |
| classifieur entraîné (~10 ms) | 0.892 | 0.860 |
| **LLM zero-shot `gpt-oss-20b`** (~6 s) | **0.968** | **0.935** |

Avec LLM (`openai/gpt-oss-120b` via Groq) :

| benchmark | résultat |
|---|---|
| Text-to-SQL, exactitude d'exécution | 0.875 (28/32), 100 % de SQL valide (qwen3.8-27b : 0.875 aussi) |
| Bout en bout, réponses justes | 0.867 (13/15 ; les 2 écarts sont des lectures plus fines des politiques) |
| Bout en bout, fidélité (LLM-juge 1-5) | 5.00 |
| Rappel / précision des citations | 1.00 / 1.00 |
| Citations inventées | 0 % |

Les résultats complets et leur analyse sont dans [`eval/results/`](eval/results/) et dans le [rapport](docs/rapport_technique.md). Le palier gratuit de Groq est limité à 100 requêtes par jour et par modèle : les scripts acceptent `--sleep` et `--resume`.

---

## Tests

```bash
python -m pytest -q     # ~40 tests, aucun appel LLM (modèles factices)
```

Couvre : sécurité SQL (écritures refusées), ingestion et métadonnées, retrievers, serveur MCP en stdio, graphe LangGraph (routes, auto-correction SQL, citations), agent ReAct, métriques, interface Streamlit.

## Structure

```
policies/                 9 politiques Markdown + front matter YAML (doc_id, version, date, owner, tags)
src/olist_assistant/
  config.py               paramètres (.env) + fabrique LLM multi-fournisseurs
  db/                     chargement CSV -> SQLite, schéma documenté, run_sql / explain_schema
  rag/                    ingestion + découpage par section, retrievers BM25 / TF-IDF / dense / hybride
  agent/                  prompts, routeurs, graphe LangGraph, agent ReAct
  tools.py                backends d'outils direct / MCP + outils LangChain
  mcp_server.py           serveur MCP (FastMCP)
  evaluation.py           métriques
  cli.py                  chat en ligne de commande
app/streamlit_app.py      interface web
eval/                     jeux de test, scripts de benchmark, résultats
scripts/                  téléchargement des données, entraînement du routeur
tests/                    tests pytest
docs/                     architecture, rapport technique, config MCP
```

## Données et licence

Jeu de données Olist : CC BY-NC-SA 4.0 (Kaggle `olistbr/brazilian-ecommerce`). Les politiques sont fictives et rédigées pour ce projet.
