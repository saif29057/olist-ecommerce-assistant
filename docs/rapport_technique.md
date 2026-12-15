# Rapport technique — E-commerce Data & Policy Assistant

**Cours** : AI Engineering — **Équipe** : Saif, Yosri — **Sujet** : E-commerce Data and Policy Assistant

---

## 1. Problématique

Les équipes d'une marketplace se posent deux types de questions :
- des questions **quantitatives** (« combien de commandes livrées en retard en 2017 ? ») dont la réponse est dans une base de données ;
- des questions **normatives** (« à quoi a droit un client livré avec 10 jours de retard ? ») dont la réponse est dans des politiques écrites ;
- et souvent les **deux à la fois** (« combien de commandes ouvrent droit à une compensation selon la politique ? »).

Objectif : un assistant qui répond en langage naturel, **justifie** ses réponses (requête SQL visible, citations des articles de politique) et dont la qualité est **mesurée**.

## 2. Données

### 2.1 Base Olist
Jeu de données public Olist (Brésil, 2016-2018) : 9 fichiers CSV chargés dans SQLite (`db/loader.py`) avec clés primaires et index.

| Table | Lignes |
|---|---|
| orders | 99 441 |
| customers | 99 441 |
| order_items | 112 650 |
| order_payments | 103 886 |
| order_reviews | 99 224 |
| products | 32 951 |
| sellers | 3 095 |
| category_translation | 71 |
| geolocation | 1 000 163 |

Nettoyage : correction des fautes dans les noms de colonnes (`product_name_lenght` → `product_name_length`), codes postaux conservés en texte (zéros initiaux), suppression du BOM UTF-8. Chaque table et colonne est documentée dans `db/schema.py` ; cette documentation alimente `explain_schema` et le prompt Text-to-SQL.

### 2.2 Politiques
Neuf politiques rédigées pour le projet (`policies/*.md`), cohérentes avec les colonnes de la base (ex. la politique de livraison définit le retard à partir de `order_delivered_customer_date` et `order_estimated_delivery_date`) afin de permettre des questions mixtes. Chaque document a un front matter YAML : `doc_id`, `title`, `category`, `version`, `effective_date`, `owner`, `tags`. Les articles sont numérotés pour être citables (`[POL-SHP-002 §5]`).

## 3. Architecture

Voir `docs/architecture.md` pour le détail. Résumé :

- **LangGraph** : `router → (retrieve_docs) → (generate_sql → execute_sql ↺) → synthesize`.
- **Outils** (`run_sql`, `search_policies`, `explain_schema`) exposés par un **serveur MCP** et utilisables par l'agent en direct ou via MCP.
- **LLM** interchangeable via `init_chat_model` (Groq par défaut : `openai/gpt-oss-120b` pour la génération, `openai/gpt-oss-20b` pour le routage et le juge).
- **Interface** Streamlit.

### 3.1 Choix de conception
1. **Graphe explicite plutôt qu'un agent libre** : moins d'appels LLM, comportement reproductible, trace exploitable pour la démonstration et le débogage. Un agent ReAct est fourni à titre de comparaison.
2. **Route `both` séquentielle** (documents puis SQL) : les règles récupérées sont injectées dans le prompt SQL, ce qui permet au modèle d'utiliser les seuils métier (7 jours, 10 mensualités, 16 % de commission…).
3. **Citations vérifiées** : une citation produite par le LLM n'est acceptée que si elle correspond à un passage effectivement récupéré.
4. **Auto-correction SQL** : l'erreur SQLite est renvoyée au modèle (3 tentatives max).
5. **Sécurité** : lecture seule garantie au niveau du moteur (pas seulement par le prompt).

## 4. Composant « small model » : routeur entraîné

Le routage est un problème de classification à 4 classes. Plutôt qu'un appel LLM à chaque question, nous entraînons un classifieur léger : TF-IDF (unigrammes/bigrammes de mots + n-grammes de caractères 2-5 sur texte normalisé) + régression logistique pondérée par classe, sur 130 questions annotées. Entraînement < 1 s, modèle ~100 Ko, inférence ~7 ms.

Il sert de routeur autonome (`ROUTER=classifier`) et de repli si le routeur LLM échoue.

Piste non réalisée : fine-tuning LoRA d'un petit modèle Text-to-SQL (ex. Qwen2.5-Coder-1.5B) sur des paires question/SQL Olist ; le benchmark Text-to-SQL est prêt à l'accueillir (`--model`).

## 5. Évaluation

### 5.1 Protocole
| Volet | Jeu | Métriques |
|---|---|---|
| Récupération | 48 questions paraphrasées (FR + EN), 52 passages pertinents annotés | Recall@k, Precision@k, Hit@k, MRR, nDCG@5 |
| Routage | 93 questions de test (distinctes de l'entraînement) | accuracy, macro-F1, matrice de confusion |
| Text-to-SQL | 32 questions avec SQL de référence vérifié (17 faciles, 11 moyennes, 4 difficiles) | exactitude d'exécution (résultats comparés, tolérance d'arrondi et de colonnes supplémentaires), taux de SQL valide, apport de l'auto-correction |
| Réponses | 15 questions de bout en bout (docs, sql, both, general) | bonne route, faits attendus présents, rappel/précision des citations, taux de citations inventées, fidélité notée 1-5 par un LLM-juge, latence |

Les questions de récupération sont volontairement **paraphrasées** (« changer d'avis » pour « rétractation ») afin de ne pas favoriser la correspondance lexicale.

### 5.2 Résultats — récupération

| retriever | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|
| BM25 (Snowball FR) | 0.594 | 0.781 | 0.927 | 0.734 | 0.776 |
| TF-IDF caractères | 0.625 | 0.885 | 0.938 | 0.770 | 0.803 |
| Dense multilingue (`paraphrase-multilingual-MiniLM-L12-v2`) | 0.615 | 0.865 | 0.906 | 0.765 | 0.791 |
| Hybride BM25 + TF-IDF (RRF, repli hors ligne) | 0.698 | 0.885 | 0.948 | 0.813 | 0.842 |
| **Hybride BM25 + dense (RRF, configuration par défaut)** | **0.729** | **0.917** | **0.969** | **0.854** | **0.878** |

Analyse : seule, la recherche dense n'est pas meilleure que les méthodes lexicales sur ce petit corpus très spécialisé (termes métier : boleto, voucher, R$). En revanche, la fusion RRF BM25 + dense est la meilleure configuration sur toutes les métriques (Recall@1 +13,5 points par rapport à BM25, MRR 0,854) : les deux familles de méthodes se trompent sur des questions différentes (lexical : paraphrases comme « changer d'avis » ; dense : termes techniques exacts). La racinisation Snowball a corrigé un échec observé (« rétracter » ≠ « rétractation »). Coût : ~15 ms par requête pour l'encodage de la question sur CPU.

### 5.3 Résultats — routage

| routeur | Accuracy | macro-F1 |
|---|---|---|
| Mots-clés | 0.570 | 0.643 |
| Classifieur entraîné | **0.892** | **0.860** |
| LLM zero-shot (`openai/gpt-oss-20b`) | **0.968** | **0.935** |

Le routeur par mots-clés classe à tort en `sql` les questions de politique formulées avec « combien de temps / combien de jours ». Le classifieur confond surtout `sql` ↔ `both` (questions de données contenant un vocabulaire de politique). Le routeur LLM est le plus précis, mais coûte un appel LLM (~6 s en moyenne avec les limites du palier gratuit, contre ~10 ms pour le classifieur) : le classifieur est un bon compromis et sert de repli.

### 5.4 Résultats — Text-to-SQL

Deux modèles via Groq, prompt et boucle d'auto-correction identiques à la production (32 questions).

| métrique | gpt-oss-120b | qwen3.8-27b |
|---|---|---|
| Exactitude d'exécution | **0.875** (28/32) | **0.875** (28/32) |
| … dont au 1er essai | 0.875 | 0.875 |
| Taux de SQL valide | 1.000 | 1.000 |
| Facile / moyen / difficile | 15/17 · 9/11 · 4/4 | 16/17 · 8/11 · 4/4 |
| Latence moyenne | 5,7 s | 4,8 s |

Comparateur : exactitude d'exécution « relâchée » (style Spider) : valeurs arrondies à 2 décimales, ordre des lignes ignoré sauf `ORDER BY`, colonnes supplémentaires tolérées, et une réponse « top-1 » qui ne renvoie que le libellé (sans la colonne de comptage de la référence) est acceptée. Ce dernier assouplissement a été ajouté après analyse des erreurs de Qwen (2 réponses justes refusées à tort) ; les résultats sont recalculés sans nouvel appel LLM (`--rescore`).

Analyse des erreurs : la plupart sont des **ambiguïtés d'interprétation** plutôt que des requêtes fausses. Les deux modèles ajoutent `order_status = 'delivered'` pour « commandes livrées en retard » et comptent les clients uniques (`customer_unique_id`) pour « États avec le plus de clients » : ces choix sont défendables, et une partie de l'écart vient donc de la formulation des questions de référence. Une vraie erreur de Qwen : « panier moyen » calculé par paiement au lieu de par commande. Aucune requête invalide : l'auto-correction n'a pas eu à intervenir.

Conclusion : un modèle de 27 B paramètres égale le 120 B sur ce schéma bien documenté, avec une latence plus faible ; la documentation du schéma (`explain_schema`) dans le prompt compte davantage que la taille du modèle.

### 5.5 Résultats — réponses de bout en bout

Routeur classifieur, génération `gpt-oss-120b`, juge `gpt-oss-120b` (15 questions), après correction du bug de citations décrit ci-dessous.

| métrique | valeur |
|---|---|
| Bonne route | 0.867 |
| Exactitude des réponses (faits attendus présents) | **0.867** (13/15) |
| Rappel / précision des citations | **1.000 / 1.000** |
| Citations inventées | **0.000** |
| Fidélité (LLM-juge, 1-5) | **5.00** |
| Latence moyenne | 9,2 s |

| route | exactitude |
|---|---|
| docs | 6/6 |
| sql | 4/4 |
| both | 2/4 |
| general | 1/1 |

**Bug trouvé grâce au benchmark** : `gpt-oss` écrit parfois les clés avec des traits d'union insécables (`POL‑SHP‑002`, U+2011). Ces citations, pourtant correctes, n'étaient pas reconnues : lors d'un premier passage le rappel des citations n'était que de 0,80. Après normalisation des tirets typographiques (test ajouté), le rappel et la précision passent à 1,00.

Les deux réponses « fausses » (route `both`) viennent d'une lecture **plus fine** des politiques que la référence, toujours avec la bonne citation :
- commandes avec plus de 7 jours de retard ouvrant droit au remboursement du port : 3 233 au lieu de 3 346, car le modèle exclut les commandes qui bénéficiaient déjà de la livraison offerte (POL-SHP-002 §3) ;
- commission 2017 : R$ 954 017 au lieu de R$ 984 929, car le modèle ne compte que les commandes effectivement livrées (les vendeurs ne sont payés qu'après livraison, POL-SEL-005 §5).

Ces écarts montrent que les questions mixtes sont les plus difficiles à évaluer automatiquement : plusieurs réponses peuvent être justifiables selon la façon dont on combine les règles. Le juge de fidélité (5/5) confirme que les réponses restent ancrées dans le contexte.

Note : le palier gratuit de Groq limite chaque modèle à 100 requêtes par jour ; les scripts disposent de `--sleep`, `--resume` (reprise des seules questions en erreur) et `--rescore` (recalcul sans appel LLM).

## 6. Tests et qualité logicielle

~40 tests pytest sans appel LLM (modèles factices de LangChain) : sécurité SQL, métadonnées, retrievers, serveur MCP réellement lancé en stdio, chemins du graphe (y compris l'auto-correction SQL), agent ReAct, métriques, rendu Streamlit (`AppTest`).

## 7. Limites et perspectives

- Politiques fictives et peu nombreuses (50 passages) : le corpus de récupération est petit ; un corpus plus grand rendrait la recherche dense et le re-ranking plus utiles.
- Le juge de fidélité est un LLM : biais possibles ; une annotation humaine d'un échantillon permettrait de le calibrer.
- Text-to-SQL : pas de sélection de schéma (le schéma complet tient dans le contexte) ; avec une base plus grande, il faudrait récupérer les tables pertinentes.
- Pistes : re-ranking cross-encoder, fine-tuning LoRA Text-to-SQL, évaluation sur Spider, mémoire de conversation persistante (checkpointer LangGraph), authentification et journalisation des requêtes.

## 8. Reproduction

Voir le README : installation, `make setup`, `make test`, `make eval`, `make eval-llm`, `make app`.
