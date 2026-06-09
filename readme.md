````markdown
# Système Intelligent de Gestion et Priorisation des Tickets Support

## Présentation du projet
Ce projet vise à automatiser la gestion des tickets support générés à partir des e-mails clients grâce à l'intelligence artificielle et au traitement automatique du langage naturel (NLP).

L’objectif est de structurer automatiquement les demandes clients et de déterminer leur niveau de priorité afin d’améliorer l’efficacité des équipes support.

Le système repose sur un modèle de Deep Learning basé sur **CamemBERT**, spécialement adapté et entraîné pour la langue française.

---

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

> **Note :** La catégorie est d'abord prédite automatiquement par le premier modèle, puis elle est injectée comme contexte textuel dans le second modèle pour déterminer la priorité de manière plus précise.

---

## Objectifs et Problématique

### Problématique
Les entreprises reçoivent un grand volume d’e-mails liés à des thématiques variées (problèmes techniques, livraison, facturation, réclamations, demandes diverses). Le traitement manuel de ces flux est lent, coûteux et soumis à la subjectivité humaine. 
*Comment automatiser efficacement à la fois la compréhension de la demande et l’évaluation de son niveau d’urgence ?*

### Objectif principal
Construire un pipeline IA de bout en bout capable de :
* Prédire la catégorie d’un ticket à partir du texte brut.
* Prédire ensuite sa priorité en combinant le texte et la catégorie identifiée.

### Objectifs secondaires
* **Automatiser** le tri initial des tickets support.
* **Réduire** drastiquement les délais de traitement des demandes.
* **Améliorer** la cohérence et l'équité des décisions de priorisation.
* **Alléger** la charge mentale des équipes support en éliminant les tâches répétitives.
* **Structurer** proprement les données textuelles entrantes.

---

## Données et Approche

### Données d'entrée
Chaque ticket de la base de données est structuré ainsi :

| Champ | Description |
| :--- | :--- |
| `ticket_text` | Message brut envoyé par le client. |
| `category` | Catégorie réelle (utilisée pour l'entraînement du Modèle 1). |
| `priority` | Niveau de priorité réel (utilisé pour l'entraînement du Modèle 2). |

### Approche retenue par modèle

* **Modèle 1 : Classification de catégorie**
  * **Entrée :** `ticket_text`
  * **Sortie :** `category` (*ex: livraison, technique, facturation...*)

* **Modèle 2 : Classification de priorité**
  * **Entrée :** `CONTEXTE: [category_predite] | MESSAGE: [ticket_text]`
  * **Sortie :** `priority` (*basse, moyenne, haute*)

### Prétraitement des données
Le pipeline de préparation des données suit les étapes suivantes :
1. Chargement et fusion des datasets bruts (`tickets.csv`).
2. Nettoyage du texte (suppression des caractères parasites, des guillemets, gestion des valeurs manquantes).
3. Encodage des labels catégoriels avec `LabelEncoder`.
4. Restructuration textuelle pour le modèle de priorité.

*Exemple de formatage pour le Modèle 2 :*
> `CONTEXTE: livraison | MESSAGE: Mon colis est en retard depuis 10 jours`

---

## Configuration Technique et Entraînement

### Modèle d’intelligence artificielle
* **Modèle de base :** `camembert-base` (Hugging Face)
* **Méthode :** Fine-tuning supervisé pour la classification de séquences (`AutoModelForSequenceClassification`).

### Technologies utilisées
* **Langage :** Python
* **Framework DL :** PyTorch
* **NLP :** Hugging Face (Transformers & Trainer API)
* **Machine Learning :** Scikit-Learn
* **Data Science :** Pandas, NumPy

### Méthodologie d’entraînement
* **Découpage du dataset :** 80% pour l'entraînement, 20% pour le test.
* **Stratification :** Application d'un split stratifié pour conserver la distribution des classes dans les deux sous-ensembles.
* **Évaluation :** Suivi rigoureux des métriques à chaque époque via :
  * L'**Accuracy** (Précision globale)
  * Le **F1-score macro** (Robuste face aux classes déséquilibrées)
  * La **Matrice de confusion**

---

## Fonctionnement du Pipeline et Exemples

### Logique du code
Le déploiement se fait via deux fonctions principales interconnectées :

```python
# Étape 1 : Prédire la catégorie
category = predict_category(message)

# Étape 2 : Prédire la priorité à partir du message et de la catégorie trouvée
priority = predict_priority(message, category)
```

### Exemples concrets d'utilisation

* **Cas 1 : Problème logistique**
  * **Entrée :** *"Mon colis est en retard"*
  * **Pipeline :** `livraison` ➔ `haute`

* **Cas 2 : Problème d'authentification**
  * **Entrée :** *"Je ne peux plus me connecter"*
  * **Pipeline :** `technique` ➔ `haute`

* **Cas 3 : Incident produit**
  * **Entrée :** *"Produit cassé à la livraison"*
  * **Pipeline :** `réclamation` ➔ `haute`

---

## Perspectives d'amélioration
* **Optimisation des modèles :** Hyperparameter tuning (Learning rate, Batch size) et augmentation de la taille du dataset d'entraînement.
* **Évolution fonctionnelle :** Passage à une classification multi-label (un ticket peut toucher plusieurs sujets) et intégration d'un module d'analyse de sentiment (détection de l'agacement client).
* **Industrialisation :** 
  * Création d'une API REST (FastAPI / Flask) pour intégration en production.
  * Automatisation du routage vers les équipes spécialisées.
  * Développement d'un Dashboard de suivi (Streamlit) pour visualiser le flux et les métriques de performance des tickets.

---

## Résultat attendu
Le système permet d’automatiser complètement et de manière transparente le traitement initial des tickets support en résolvant simultanément la **compréhension du besoin client** (la catégorie) et l'**évaluation du niveau d’urgence opérationnel** (la priorité).