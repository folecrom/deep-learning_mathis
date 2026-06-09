## Performances et Évaluation du PoC

### 1. Classification de la Catégorie (Modèle 1 - CamemBERT)
Le premier modèle affiche une excellente robustesse pour isoler le sujet principal du ticket :
* **Accuracy globale :** 95 %
* **F1-Score Macro :** 94 %

| Catégorie | Précision | Rappel (Recall) | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **information** | 1.00 | 1.00 | 1.00 | 20 |
| **livraison** | 0.87 | 1.00 | 0.93 | 20 |
| **reclamation** | 1.00 | 0.75 | 0.86 | 16 |
| **remboursement** | 0.95 | 0.95 | 0.95 | 20 |
| **technique** | 0.95 | 1.00 | 0.97 | 19 |

> 💡 **Analyse du Rappel :** La catégorie `reclamation` possède un rappel plus faible (75 %). Le modèle a tendance à requalifier une réclamation comportant des termes logistiques (ex: *"Le produit est cassé à la livraison"*) dans la catégorie globale `livraison`.

---

### 2. Classification de la Priorité (Modèle 2) : Benchmark des Architectures

Nous avons mis en concurrence trois exécutions pour déterminer la priorité (Basse, Moyenne, Haute). Voici la comparaison directe des résultats :

| Architecture / Modèle | Configuration | Accuracy | F1-Score Macro | Perte (Loss) | Statut / Diagnostic |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **CamemBERT-base** | Fine-Tuning standard | **75,9 %** | **72,1 %** | 0,614 | **Gagnant.** Excellente capacité de généralisation sémantique. |
| **Bi-LSTM Custom** | *From Scratch* + Early Stopping | **64,2 %** | **61,3 %** | 0,689 | Réseau stable. L'arrêt se déclenche à l'époque 13 pour éviter la dérive. |
| **Bi-LSTM V2** | *From Scratch* sans garde-fou | **53,7 %** | **50,8 %** | 0,113 | **Surapprentissage (*Overfitting*) critique.** Le modèle apprend par cœur (Loss très basse) mais s'effondre sur le test. |

#### Analyse détaillée du modèle CamemBERT (Priorité)

| Priorité | Précision | Rappel (Recall) | F1-Score |
| :--- | :---: | :---: | :---: |
| **Basse** | 0,75 | 0,89 | 0,82 |
| **Haute** | 0,81 | 0,84 | 0,82 |
| **Moyenne** | 0,66 | 0,44 | 0,53 |

* **Priorité Basse :** 64 tickets sur 72 correctement classés.
* **Priorité Haute :** 63 tickets sur 75 correctement classés.
* **Priorité Moyenne :** 21 tickets sur 48 correctement classés.

> 📊 **Bilan de la comparaison :** > 1. **Supériorité des Transformers :** CamemBERT surpasse largement les architectures *From Scratch* (+11,7 % d'accuracy). Le volume de données du PoC est trop restreint pour qu'un modèle LSTM apprenne seul toutes les subtilités du français sans pré-entraînement massif.
> 2. **Le piège de la classe Moyenne :** Peu importe le modèle, la priorité `Moyenne` reste difficile à prédire (F1 de 0,53). Les expressions des clients y sont floues et se confondent sémantiquement avec les classes `Basse` et `Haute`. Cependant, le système distingue parfaitement le très urgent du non-urgent, validant son utilité métier.