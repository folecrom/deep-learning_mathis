## Évaluation des résultats du PoC

### Performance du modèle

Le modèle CamemBERT entraîné sur les tickets support a obtenu les résultats suivants sur le jeu de test :

| Métrique       | Valeur |
| -------------- | ------ |
| Accuracy       | 75,9 % |
| F1-Score Macro | 72,1 % |
| Loss           | 0,614  |

Ces résultats montrent que le modèle est capable de prédire correctement la priorité d'un ticket dans environ 3 cas sur 4.

L'accuracy de 75,9 % indique une bonne capacité globale de classification tandis que le F1-Score Macro de 72,1 % démontre que les performances restent relativement équilibrées entre les différentes classes de priorité.

### Analyse par niveau de priorité

| Priorité | Precision | Recall | F1-Score |
| -------- | --------- | ------ | -------- |
| Basse    | 0,75      | 0,89   | 0,82     |
| Haute    | 0,81      | 0,84   | 0,82     |
| Moyenne  | 0,66      | 0,44   | 0,53     |

Les classes « basse » et « haute » sont correctement identifiées avec un F1-Score supérieur à 0,80.

En revanche, la classe « moyenne » présente des performances plus faibles avec un F1-Score de 0,53. La matrice de confusion montre que les tickets de priorité moyenne sont fréquemment confondus avec les priorités basse ou haute.

Cette situation peut s'expliquer par le fait que les tickets de priorité moyenne contiennent souvent des caractéristiques proches des deux autres catégories, ce qui rend leur distinction plus difficile pour le modèle.

### Analyse de la matrice de confusion

La matrice de confusion met en évidence que :

* 64 tickets sur 72 de priorité basse sont correctement classés.
* 63 tickets sur 75 de priorité haute sont correctement classés.
* 21 tickets sur 48 de priorité moyenne sont correctement classés.

Les principales erreurs concernent donc les tickets de priorité moyenne.

Cependant, le modèle parvient à bien distinguer les situations les plus critiques des situations les moins urgentes, ce qui est particulièrement intéressant dans un contexte métier de gestion du support client.

---

## Impact métier potentiel

Les résultats obtenus démontrent la faisabilité d'une automatisation de la priorisation des tickets support.

L'intégration d'un tel système permettrait :

* d'automatiser le tri initial des demandes clients ;
* de réduire le temps consacré à la qualification manuelle des tickets ;
* d'accélérer la prise en charge des demandes urgentes ;
* d'améliorer l'homogénéité des décisions de priorisation ;
* de réduire la charge opérationnelle des équipes support.

Même avec une précision d'environ 76 %, le modèle peut être utilisé comme outil d'aide à la décision plutôt que comme système entièrement autonome.

Par exemple, la priorité prédite pourrait être proposée automatiquement à l'agent support lors de la création du ticket, qui conserverait la possibilité de la modifier si nécessaire.

Cette approche permettrait de bénéficier immédiatement des gains de productivité tout en limitant les risques liés aux erreurs de classification.

---

## Conclusion

Le PoC valide la capacité d'un modèle de traitement automatique du langage naturel à analyser des e-mails clients et à prédire leur niveau de priorité avec des performances satisfaisantes.

Les résultats obtenus montrent un réel potentiel d'industrialisation du système. Des améliorations futures, notamment par l'augmentation du volume de données d'entraînement, l'équilibrage des classes et l'optimisation des hyperparamètres, pourraient permettre d'augmenter davantage la précision du modèle et son impact opérationnel.
