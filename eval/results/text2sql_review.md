## Text-to-SQL — revue manuelle des échecs

L'exactitude d'exécution stricte compare les résultats à ceux d'une requête de référence.
Chaque échec des 4 configurations a été relu et classé :

- **format** : réponse juste mais présentée autrement (tableau pivoté, mois `11` au lieu de `2017-11`) ;
- **ambiguïté** : interprétation défendable d'une question ambiguë
  (« clients » = personnes uniques `customer_unique_id` ; « commandes livrées » = `order_status = 'delivered'`,
  ce qui exclut 1 commande ayant une date de livraison mais un autre statut ; « article vendu » = commande livrée) ;
- **erreur** : requête réellement fausse.

| configuration | exactitude stricte | format | ambiguïté | erreur réelle | exactitude après revue |
|---|---|---|---|---|---|
| gpt-oss-120b, zero-shot | 28/32 (0.875) | 0 | 4 (t2s_05, 10, 14, 28) | 0 | 32/32 |
| qwen3.8-27b, zero-shot | 28/32 (0.875) | 0 | 3 (t2s_10, 14, 28) | 1 (t2s_27 : panier moyen calculé par paiement et non par commande) | 31/32 |
| gpt-oss-120b, 3-shot dynamique | 27/32 (0.844) | 2 (t2s_23, 30) | 3 (t2s_05, 10, 28) | 0 | 32/32 |
| **qwen3.8-27b, 3-shot dynamique** | **31/32 (0.969)** | 0 | 1 (t2s_10) | 0 | 32/32 |

Lecture : les exemples few-shot alignent surtout les **conventions** (agrégation par commande, filtres de date) :
ils corrigent la seule vraie erreur (Qwen, t2s_27, grâce à l'exemple « montant moyen payé par commande ») et
réduisent les écarts d'interprétation de Qwen. Pour gpt-oss-120b, qui ne faisait déjà aucune erreur réelle,
l'effet est neutre (variation dans le bruit : un écart de format en plus).
