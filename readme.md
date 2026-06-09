# 🎫 Système Intelligent de Gestion et Priorisation des Tickets Support

## 📌 Présentation du projet

Ce projet vise à automatiser la gestion des tickets support générés à partir des e-mails clients grâce à l'intelligence artificielle et au traitement automatique du langage naturel (NLP).

L'objectif principal est d'analyser automatiquement le contenu d'un e-mail afin de déterminer son niveau de priorité et d'aider les équipes support à traiter les demandes plus efficacement.

Le système s'appuie sur un modèle de Deep Learning basé sur **CamemBERT**, spécialement adapté à la langue française.

---

# 🎯 Objectifs

## Objectif principal

Développer un système capable de prédire automatiquement la priorité d'un ticket support à partir :

* du contenu du message client ;
* de la catégorie associée au ticket.

## Objectifs secondaires

* Automatiser le tri des demandes clients.
* Réduire les délais de traitement.
* Uniformiser la priorisation des tickets.
* Améliorer l'efficacité des équipes support.
* Réduire les erreurs humaines de classification.

---

# ❓ Problématique

Les entreprises reçoivent quotidiennement de nombreux e-mails liés à :

* des problèmes techniques ;
* des retards de livraison ;
* des réclamations ;
* des demandes d'informations ;
* des problèmes de facturation.

Le traitement manuel de ces demandes est chronophage et peut entraîner des erreurs de priorisation.

Comment automatiser l'analyse de ces e-mails afin d'identifier rapidement les demandes les plus urgentes ?

---

# 🏗️ Architecture du système

```text
E-mails Clients
       │
       ▼
Création du Ticket
       │
       ▼
Prétraitement des données
       │
       ▼
Construction du texte :
CONTEXTE + MESSAGE
       │
       ▼
Tokenisation CamemBERT
       │
       ▼
Modèle Deep Learning
(Fine-Tuning CamemBERT)
       │
       ▼
Prédiction de la priorité
       │
       ▼
Traitement par le Support
```

---

# 📥 Données d'entrée

Chaque ticket contient les informations suivantes :

| Champ       | Description                           |
| ----------- | ------------------------------------- |
| ticket_text | Message envoyé par le client          |
| category    | Catégorie du ticket                   |
| priority    | Priorité réelle (pour l'entraînement) |

### Exemple

| ticket_text                               | category  | priority |
| ----------------------------------------- | --------- | -------- |
| Mon colis est perdu depuis 10 jours       | livraison | haute    |
| Je ne peux plus me connecter à mon compte | technique | critique |

---

# Prétraitement des données

Les étapes de préparation comprennent :

1. Chargement des jeux de données.
2. Fusion des tickets historiques et des tickets générés.
3. Nettoyage des données.
4. Suppression des valeurs manquantes.
5. Encodage des classes de priorité.
6. Création d'une représentation textuelle enrichie.

### Format utilisé

```text
CONTEXTE: livraison | MESSAGE: Mon colis est en retard depuis 10 jours
```

Cette structure permet au modèle de mieux exploiter les informations contextuelles du ticket.

---

# Modèle d'Intelligence Artificielle

## Modèle utilisé

```python
camembert-base
```

Le modèle est fine-tuné sur un jeu de données de tickets support afin d'apprendre à associer :

* le contexte métier ;
* le contenu du message ;
* le niveau de priorité.

---

#  Technologies utilisées

* Python
* PyTorch
* Hugging Face Transformers
* Scikit-Learn
* Pandas
* NumPy
* CamemBERT

---

#  Méthodologie d'entraînement

## Découpage du dataset

* 80 % Entraînement
* 20 % Test

Le découpage est effectué avec un échantillonnage stratifié afin de conserver la répartition des classes.

```python
train_test_split(
    test_size=0.2,
    stratify=df["label"]
)
```

---

# Évaluation du modèle

Les performances sont évaluées à l'aide de :

## Accuracy

Mesure le pourcentage global de bonnes prédictions.

## F1-Score Macro

Permet d'évaluer équitablement toutes les classes, même les moins représentées.

## Matrice de confusion

Permet d'identifier les erreurs de classification entre les différentes priorités.

---

# 🔍 Fonction de prédiction

Le modèle peut être utilisé pour prédire la priorité d'un nouveau ticket.

### Exemple

```python
predict(
    "Mon colis est en retard depuis 10 jours",
    "livraison"
)
```

### Résultat attendu

```text
Haute
```

---

# 🧪 Cas d'utilisation

## Cas 1 : Retard de livraison

### Entrée

```text
Catégorie : livraison

Message :
Mon colis est en retard depuis 10 jours.
```

### Sortie

```text
Priorité : Haute
```

---

## Cas 2 : Problème de connexion

### Entrée

```text
Catégorie : technique

Message :
Je ne peux plus accéder à mon compte.
```

### Sortie

```text
Priorité : Critique
```

---

## Cas 3 : Produit endommagé

### Entrée

```text
Catégorie : réclamation

Message :
Le produit est arrivé cassé.
```

### Sortie

```text
Priorité : Haute
```

---

# Perspectives d'amélioration

Plusieurs évolutions peuvent être envisagées :

* Classification automatique de la catégorie du ticket.
* Détection du sentiment du client.
* Affectation automatique à l'équipe compétente.
* Génération automatique de réponses.
* Intégration avec des outils CRM.
* Tableau de bord temps réel.
* Gestion multilingue.
* Détection des tickets critiques en temps réel.

---

# Résultat attendu

Le système permet d'automatiser la gestion des tickets support issus des e-mails clients grâce à un modèle de traitement automatique du langage naturel basé sur CamemBERT.

Après analyse du contenu du message et de son contexte, le modèle prédit automatiquement la priorité du ticket afin d'aider les équipes support à traiter les demandes de manière plus rapide, cohérente et efficace.

---


