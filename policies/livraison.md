---
doc_id: POL-SHP-002
title: Politique de livraison et délais
category: livraison
version: "3.0"
effective_date: 2018-01-01
owner: Logistique
tags: [livraison, délai, retard, frais de port, transporteur, compensation]
---

# Politique de livraison et délais

## 1. Date de livraison estimée
Une date de livraison estimée (`order_estimated_delivery_date`) est communiquée au client au moment de l'achat. Elle tient compte du délai de préparation du vendeur, du délai du transporteur et de la distance entre l'État du vendeur et celui du client.

## 2. Délai de remise au transporteur
Le vendeur doit remettre le colis au transporteur avant la **date limite d'expédition** (`shipping_limit_date`), en général **2 jours ouvrés** après l'approbation du paiement. Un dépassement est considéré comme un retard imputable au vendeur (voir POL-SEL-005).

## 3. Frais de port
Les frais de port (`freight_value`) sont calculés par article selon le poids, le volume et la distance. Ils sont affichés avant le paiement et ne peuvent pas être modifiés après la commande. La livraison est **offerte** pour les commandes d'un montant de produits supérieur ou égal à **R$ 199** expédiées à l'intérieur d'un même État.

## 4. Définition d'un retard
Une commande est considérée **en retard** lorsque la date de livraison effective (`order_delivered_customer_date`) est postérieure à la date estimée (`order_estimated_delivery_date`).

## 5. Compensation en cas de retard
- Retard de 1 à 7 jours : aucun dédommagement automatique ; le client peut contacter le service client.
- Retard de **plus de 7 jours** : remboursement automatique des **frais de port** de la commande sous forme de bon d'achat.
- Retard de **plus de 15 jours** : le client peut annuler la commande et obtenir un **remboursement intégral**, même si le colis est livré ensuite.

## 6. Colis perdu ou endommagé
Un colis non livré **30 jours** après la date estimée est considéré comme perdu. Le client est alors intégralement remboursé et le vendeur peut ouvrir une réclamation auprès du transporteur. Un colis endommagé à la livraison doit être signalé dans les **48 heures** avec photos.

## 7. Zones de livraison
La marketplace livre dans les 27 unités fédératives du Brésil. Les délais estimés sont plus longs pour les États du Nord et du Nord-Est (par ex. AM, RR, AP, PA) en raison de la distance aux centres logistiques de São Paulo.
