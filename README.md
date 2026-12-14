# E-commerce Data & Policy Assistant (Olist)

Projet de fin de cours **AI Engineering** — Saif & Yosri.

Assistant conversationnel qui répond aux questions métier d'une marketplace e-commerce
en combinant :

- une **base de données** (jeu de données public Olist, ~100k commandes, chargé dans SQLite) interrogée en Text-to-SQL ;
- un corpus de **politiques métier** (retours, livraison, paiement, …) interrogé en RAG avec citations ;
- un **routeur LangGraph** qui envoie chaque question vers SQL, vers les documents, ou vers les deux.

> Documentation complète en cours de rédaction (voir `docs/`).
