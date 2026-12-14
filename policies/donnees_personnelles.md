---
doc_id: POL-PRV-007
title: Politique de protection des données personnelles (LGPD)
category: confidentialité
version: "1.0"
effective_date: 2018-08-14
owner: DPO
tags: [LGPD, données personnelles, confidentialité, anonymisation, suppression]
---

# Politique de protection des données personnelles (LGPD)

## 1. Cadre légal
La marketplace traite les données personnelles conformément à la Lei Geral de Proteção de Dados (LGPD, loi n° 13.709/2018).

## 2. Données collectées
Nom, adresse de livraison, code postal, ville, État, e-mail, téléphone et historique de commandes. Les données de carte bancaire ne sont pas conservées (POL-PAY-003, article 6).

## 3. Anonymisation des données analytiques
Les jeux de données utilisés pour l'analyse sont **anonymisés** : les clients, vendeurs et commandes y sont identifiés par des identifiants hachés (`customer_id`, `customer_unique_id`, `seller_id`), seuls les **5 premiers chiffres** du code postal sont conservés et les noms des entreprises citées dans les avis sont remplacés par des noms de maisons de Game of Thrones.

## 4. Durée de conservation
Les données de commande sont conservées **5 ans** à des fins comptables et fiscales. Les données de navigation sont conservées 6 mois.

## 5. Droits des personnes
Tout client peut demander l'accès, la rectification, la portabilité ou la suppression de ses données. La demande est traitée sous **15 jours** par le DPO.

## 6. Accès des agents et outils
Les outils internes (y compris l'assistant IA) n'accèdent aux données qu'en **lecture seule** et uniquement aux données anonymisées.
