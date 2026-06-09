````markdown
# Système Intelligent de Gestion et Priorisation des Tickets Support

## Présentation du projet
Ce projet vise à automatiser la gestion des tickets support générés à partir des e-mails clients grâce à l'intelligence artificielle et au traitement automatique du langage naturel (NLP).

L’objectif est de structurer automatiquement les demandes clients et de déterminer leur niveau de priorité afin d’améliorer l’efficacité des équipes support.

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

### Architecture du Modèle d'Intelligence Artificielle
Pour ce modèle de priorisation, le choix s'est porté sur une architecture sur-mesure construite **from scratch** en PyTorch, plutôt que sur un modèle pré-entraîné lourd :

* **Pipeline de Tokenisation :** Tokeniseur personnalisé basé sur la fréquence lexicale (*Vocabulary Counter*), limité aux 10 000 mots les plus fréquents (`max_vocab = 10000`).
* **Gestion des séquences :** Troncature et complétion (*Padding*) fixe à une longueur maximale de 60 tokens (`max_len = 60`).
* **Réseau de Neurones :**
  * Une couche d'**Embedding** (dimension 128) pour projeter les tokens dans un espace vectoriel continu.
  * Un **LSTM Bidirectionnel (Bi-LSTM)** (dimension cachée de 128) capable de capturer le contexte sémantique de gauche à gauche et de droite à gauche.
  * Une opération de **Max Pooling** temporel sur les sorties de l'LSTM pour extraire les caractéristiques et les mots-clés les plus saillants du message.
  * Une régularisation forte par **Dropout (0.5)** pour limiter drastiquement le surapprentissage (*overfitting*).
  * Un classifieur dense multi-couches (Dense -> ReLU -> Dropout -> Dense).

### Technologies utilisées
* **Langage :** Python
* **Framework DL :** PyTorch (`torch.nn`, `Dataset`, `DataLoader`)
* **Machine Learning & Data Science :** Scikit-Learn, Pandas, NumPy
* **Visualisation :** Matplotlib (Suivi des courbes d'apprentissage)

### Méthodologie et Hyperparamètres d’entraînement
* **Structuration sémantique de l'entrée :** `CAT:[category] MSG:[ticket_text]` (permet d'injecter la catégorie comme contexte avant le message brut).
* **Découpage du dataset :** 80% pour l'entraînement, 20% pour le test avec stratification stricte selon les classes de priorité.
* **Optimisation :** Optimiseur **AdamW** avec un taux d'apprentissage de $3 \times 10^{-4}$ (`lr=3e-4`) et une pénalité de poids (`weight_decay=0.01`).
* **Entraînement :** Exécuté sur **30 époques** avec des lots de taille 32 (*batch size = 32*).
* **Évaluation :** Calcul de la perte via une `CrossEntropyLoss` et génération automatique à la fin de l'entraînement d'un graphique d'évolution de l'**Accuracy**, du **F1-score macro** et de la **Loss** via Matplotlib pour analyser la convergence.

---

## Fonctionnement du Pipeline et Exemples

### Logique du code (Inférence)
La prédiction finale de la priorité s'appuie sur la concaténation de la catégorie (prédite par le premier modèle) et du texte du ticket, passés à travers notre fonction d'encodage custom avant d'interroger le modèle PyTorch :

```python
def predict(text, category):
    # Formate l'entrée pour correspondre à la structure apprise par le LSTM
    text = f"CAT:{category} MSG:{text}"
    seq = encode(text)
    
    tensor = torch.tensor([seq], dtype=torch.long).to(device)
    
    model.eval()
    with torch.no_grad():
        out = model(tensor)
        pred = torch.argmax(out, dim=1).item()
        
    return le.inverse_transform([pred])[0]
```

### Exemples de comportement attendus (Intégration Finale)

* **Cas 1 : Problème logistique**
  * **Entrée :** *"Mon colis est en retard"*
  * **Pipeline sémantique :** `CAT:livraison MSG:Mon colis est en retard` ➔ `haute`

* **Cas 2 : Problème d'authentification**
  * **Entrée :** *"Je ne peux plus me connecter"*
  * **Pipeline sémantique :** `CAT:technique MSG:Je ne peux plus me connecter` ➔ `haute`

* **Cas 3 : Incident produit**
  * **Entrée :** *"Le produit est cassé à la livraison"*
  * **Pipeline sémantique :** `CAT:livraison MSG:Le produit est cassé à la livraison` ➔ `haute`

---

## Perspectives d'amélioration
* **Plongements de mots pré-entraînés (*Pre-trained Embeddings*) :** Remplacer la couche d'embedding initialisée au hasard par des poids pré-entraînés de type **FastText** ou **GloVe** en français pour donner au modèle une meilleure compréhension innée du vocabulaire dès la première époque.
* **Équilibrage de la classe Moyenne :** Appliquer des techniques de rééchantillonnage ou ajuster les poids de la fonction de perte (`pos_weight` ou `weight` dans la CrossEntropyLoss) pour donner plus d'importance à la priorité moyenne qui a tendance à être étouffée par les priorités extrêmes.
* **Industrialisation et API :** * Exporter le modèle entraîné au format ultra-léger **ONNX** ou enregistrer le dictionnaire de poids (`state_dict`) et le dictionnaire `word2idx` au format JSON pour des temps d'inférence inférieurs à la milliseconde.
  * Création d'une API REST (FastAPI) pour l'intégration en production.
  * Développement d'un Dashboard de suivi (Streamlit) pour visualiser le flux de tickets en temps réel.

---

## Résultat attendu
Le système permet d’automatiser complètement et de manière transparente le traitement initial des tickets support en résolvant simultanément la **compréhension du besoin client** (via le Modèle 1) et l'**évaluation du niveau d’urgence opérationnel** grâce à une architecture Bi-LSTM sur-mesure, rapide, légère et facilement modifiable (via le Modèle 2).
```