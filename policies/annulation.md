---
doc_id: POL-CAN-004
title: Politique d'annulation de commande
category: annulation
version: "1.2"
effective_date: 2017-09-01
owner: Service Client
tags: [annulation, canceled, unavailable, remboursement]
---

# Politique d'annulation de commande

## 1. Annulation par le client
Le client peut annuler gratuitement sa commande tant qu'elle n'a pas été remise au transporteur (`order_delivered_carrier_date` vide). Le remboursement intégral est déclenché sous **48 heures**.
Après la remise au transporteur, la demande est traitée comme un retour (POL-RET-001).

## 2. Annulation automatique
Une commande est annulée automatiquement (`order_status = 'canceled'`) dans les cas suivants :
- boleto non payé à l'échéance (POL-PAY-003, article 3) ;
- paiement refusé par l'émetteur de la carte ;
- vendeur n'ayant pas expédié **5 jours ouvrés** après la date limite d'expédition.

## 3. Produit indisponible
Si le vendeur ne peut pas honorer la commande faute de stock, la commande passe au statut `unavailable`. Le client est remboursé intégralement et reçoit un bon d'achat de courtoisie de **R$ 20**. Le vendeur reçoit une pénalité (POL-SEL-005).

## 4. Statuts de commande
Cycle normal : `created` → `approved` → `invoiced` → `processing` → `shipped` → `delivered`. Les statuts finaux d'échec sont `canceled` et `unavailable`.
