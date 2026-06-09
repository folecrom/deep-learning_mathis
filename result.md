## Architecture du système
Le système fonctionne en deux étapes indépendantes sous forme de pipeline en cascade :

```text
       Email client
            │
            ▼
┌───────────────────────────┐
│ Modèle 1 : Classification │
│      de la catégorie      │
└───────────┬───────────────┘
            │
            ▼
    Catégorie prédite
            │
            ▼
┌───────────────────────────┐
│ Modèle 2 : Classification │
│      de la priorité       │
└───────────┬───────────────┘
            │
            ▼
     Priorité finale
```

> 💡 **Stratégie d'entraînement (R&D vs Production) :** Pour concevoir un système robuste, le **Modèle 2** a été entraîné en utilisant la catégorie réelle (*ground truth*) comme contexte textuel. Cela a permis d'isoler son apprentissage et d'éviter la propagation d'erreurs en cascade lors du développement. En production, les deux modèles sont assemblés séquentiellement (la sortie du Modèle 1 sert d'entrée au Modèle 2).

---


## Configuration Technique
* **Modèle de base :** `camembert-base` (Hugging Face)
* **Méthode :** Fine-tuning supervisé pour la classification de séquences (`AutoModelForSequenceClassification`).
* **Technologies :** Python, PyTorch, Hugging Face (Transformers & Trainer API), Scikit-Learn, Pandas, NumPy.
* **Méthodologie :** Découpage du dataset en 80% entraînement / 20% test avec stratification des classes.

---

## Performances et Évaluation du PoC

### 1. Modèle de Classification de Catégorie (Modèle 1)
Le premier modèle affiche une excellente robustesse globale :
* **Accuracy globale :** 95 %
* **F1-Score Macro :** 94 %

| Catégorie | Précision | Rappel (Recall) | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **information** | 1.00 | 1.00 | 1.00 | 20 |
| **livraison** | 0.87 | 1.00 | 0.93 | 20 |
| **reclamation** | 1.00 | 0.75 | 0.86 | 16 |
| **remboursement** | 0.95 | 0.95 | 0.95 | 20 |
| **technique** | 0.95 | 1.00 | 0.97 | 19 |

> **Analyse du Modèle 1 :** La catégorie `reclamation` possède un rappel de 75 %. Le modèle a parfois tendance à requalifier une réclamation comportant des termes logistiques (ex: *"Le produit est cassé à la livraison"*) dans la catégorie globale `livraison`.

### 2. Modèle de Classification de Priorité (Modèle 2)
Le second modèle valide la faisabilité de la priorisation automatique avec des performances satisfaisantes pour un premier PoC :
* **Accuracy globale :** 75,9 %
* **F1-Score Macro :** 72,1 %
* **Loss de validation :** 0,614

| Priorité | Précision | Rappel (Recall) | F1-Score |
| :--- | :---: | :---: | :---: |
| **Basse** | 0,75 | 0,89 | 0,82 |
| **Haute** | 0,81 | 0,84 | 0,82 |
| **Moyenne** | 0,66 | 0,44 | 0,53 |

#### Analyse de la matrice de confusion (Priorité)
* **Priorité Basse :** 64 tickets sur 72 correctement classés.
* **Priorité Haute :** 63 tickets sur 75 correctement classés.
* **Priorité Moyenne :** 21 tickets sur 48 correctement classés.

> **Analyse du Modèle 2 :** Les classes extrêmes (`basse` et `haute`) sont très bien identifiées (F1-Score > 0,80). En revanche, la classe `moyenne` est plus faible (0,53). La matrice de confusion montre que les tickets de priorité moyenne partagent des caractéristiques lexicales communes avec les deux autres catégories, créant une zone de flou pour l'IA. Cependant, **le modèle distingue parfaitement le très urgent du non-urgent**, ce qui remplit l'objectif métier principal.

---

## Fonctionnement du Pipeline et Code

Le déploiement se fait via deux fonctions principales interconnectées :

```python
# Étape 1 : Prédire la catégorie
category = predict_category(message)

# Étape 2 : Prédire la priorité à partir du message et de la catégorie trouvée
priority = predict_priority(message, category)
```

### Exemples de prédictions brutes (Modèle 1)
1. *"Mon colis est en retard depuis 10 jours"* ➔ **livraison**
2. *"Je ne peux plus me connecter à mon compte"* ➔ **technique**
3. *"Le produit est cassé à la livraison"* ➔ **livraison**

---

## Impact métier potentiel

Même avec une précision globale de 76 % sur la priorité, ce système apporte une forte valeur ajoutée en tant qu'**outil d'aide à la décision** (approche *Human-in-the-loop*) :

* **Automatisation du tri initial** : Réduction drastique du temps passé par les agents à qualifier et catégoriser manuellement les tickets à leur ouverture.
* **Accélération des urgences** : Identification immédiate des tickets de priorité `haute` pour un traitement instantané, améliorant la satisfaction client (SLA).
* **Homogénéisation des décisions** : Réduction de la subjectivité humaine lors de l'évaluation de la priorité d'une demande.
* **Intégration transparente** : La priorité et la catégorie prédites peuvent être suggérées automatiquement dans l'interface de l'agent CRM, qui conserve le dernier mot pour valider ou ajuster le choix de l'IA.

---

## Perspectives d'amélioration

* **Équilibrage et Augmentation des données** : Augmenter le volume de données d'entraînement, en particulier pour les tickets de priorité `moyenne` et de catégorie `reclamation` afin de clarifier les frontières de décision.
* **Optimisation des hyperparamètres** : Fine-tuning fin du taux d'apprentissage (*learning rate*) et de la taille des lots (*batch size*).
* **Évolution fonctionnelle** : Intégration d'une classification multi-label (un ticket multi-sujet) et d'un module d'analyse de sentiment (détection de l'insatisfaction ou de la colère du client).
* **Industrialisation** : Création d'une API REST (FastAPI) pour interconnecter le modèle au CRM ou à la boîte mail de support, et développement d'un tableau de bord de suivi (Streamlit).