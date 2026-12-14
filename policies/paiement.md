---
doc_id: POL-PAY-003
title: Politique de paiement
category: paiement
version: "1.4"
effective_date: 2017-06-01
owner: Finance
tags: [paiement, carte de crédit, boleto, voucher, carte de débit, paiement échelonné, parcelas]
---

# Politique de paiement

## 1. Moyens de paiement acceptés
Quatre moyens de paiement sont acceptés : **carte de crédit** (`credit_card`), **boleto bancário** (`boleto`), **bon d'achat** (`voucher`) et **carte de débit** (`debit_card`). Une même commande peut combiner plusieurs moyens de paiement ; chaque paiement est identifié par `payment_sequential`.

## 2. Paiement échelonné (parcelas)
Le paiement par carte de crédit peut être échelonné jusqu'à **24 mensualités** (`payment_installments`).
- Jusqu'à **10 mensualités** : sans intérêts pour le client.
- De 11 à 24 mensualités : intérêts de **1,99 % par mois** appliqués par l'émetteur de la carte.
- Montant minimum par mensualité : **R$ 10**.
Le boleto, la carte de débit et le bon d'achat sont toujours réglés en une seule fois.

## 3. Boleto bancário
Le boleto doit être payé avant sa date d'échéance, fixée à **3 jours ouvrés** après la commande. La confirmation bancaire (`order_approved_at`) peut prendre jusqu'à 2 jours ouvrés. Un boleto non payé à l'échéance entraîne l'annulation automatique de la commande.

## 4. Approbation du paiement
Les paiements par carte sont approuvés en général en quelques minutes. Une commande n'est transmise au vendeur qu'après approbation. Les commandes suspectées de fraude peuvent être bloquées jusqu'à 48 heures pour analyse.

## 5. Bons d'achat
Les bons d'achat peuvent couvrir tout ou partie d'une commande. Le solde restant doit être réglé par un autre moyen. Les conditions d'émission et de validité des bons sont décrites dans POL-PRO-008.

## 6. Sécurité
Les données de carte ne sont jamais stockées par la marketplace ; elles sont traitées par un prestataire certifié PCI-DSS.
