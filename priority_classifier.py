# =========================
# 1. IMPORTS
# =========================
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

# Gestion du device (GPU si disponible, sinon CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Utilisation de l'appareil : {device}")

# =========================
# 2. LOAD DATA & FUSION
# =========================
df_original = pd.read_csv(
    "tickets.csv",
    encoding="latin1",
    engine="python",
    header=None
)
df_original[0] = df_original[0].astype(str)
df_original = df_original[0].str.rsplit(",", n=2, expand=True)
df_original.columns = ["ticket_text", "category", "priority"]
df_original = df_original.replace('"', '', regex=True)
df_original = df_original.iloc[1:].reset_index(drop=True)

# 2. Chargement du nouveau fichier contenant les 500 tickets générés
df_supplementaire = pd.read_csv(
    "tickets_supplementaires.csv",
    encoding="latin1"
)

df = pd.concat([df_original, df_supplementaire], ignore_index=True)

# =========================
# 3. CLEAN
# =========================
df = df.dropna(subset=["ticket_text", "category", "priority"])
print("DATASET SIZE TOTAL (Après Fusion):", df.shape)

# =========================
# 4. LABEL ENCODING
# =========================
le = LabelEncoder()
df["label"] = le.fit_transform(df["priority"])

print("\nMapping classes:")
print(dict(zip(le.classes_, le.transform(le.classes_))))

# =========================
# 5. INPUT TEXT (STRUCTURE AMÉLIORÉE)
# =========================
df["input_text"] = (
    "CONTEXTE: " + df["category"].astype(str)
    + " | MESSAGE: " + df["ticket_text"].astype(str)
)

# =========================
# 6. TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    df["input_text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# =========================
# 7. TOKENIZER
# =========================
MODEL_NAME = "camembert-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

train_encodings = tokenizer(
    list(X_train),
    truncation=True,
    padding=True,
    max_length=128
)

test_encodings = tokenizer(
    list(X_test),
    truncation=True,
    padding=True,
    max_length=128
)

# =========================
# 8. DATASET
# =========================
class TicketDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = TicketDataset(train_encodings, list(y_train))
test_dataset = TicketDataset(test_encodings, list(y_test))

# =========================
# 9. MODEL
# =========================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(le.classes_)
).to(device)

# =========================
# 10. METRICS FUNCTION
# =========================
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='macro') # Macro pour surveiller équitablement toutes les classes
    return {'accuracy': acc, 'f1_macro': f1}

# =========================
# 11. TRAINING ARGUMENTS (HYPERPARAMÈTRES OPTIMISÉS)
# =========================
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=8,                
    per_device_train_batch_size=16,     
    per_device_eval_batch_size=16,
    learning_rate=2e-5,                
    weight_decay=0.01,
    logging_dir="./logs",
    eval_strategy="epoch",        
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    disable_tqdm=False
)

# =========================
# 12. TRAINER
# =========================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics    
)

# =========================
# 13. TRAINING
# =========================
print("\nDébut de l'entraînement...")
trainer.train()

# =========================
# 14. EVALUATION
# =========================
results = trainer.evaluate()
print("\nEVALUATIONS FINALES :", results)

preds = trainer.predict(test_dataset)
y_pred = np.argmax(preds.predictions, axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =========================
# 15. PREDICTION FUNCTION
# =========================
def predict(ticket_text, category):
    # Doit utiliser exactement le même formatage qu'à l'entraînement
    input_text = f"CONTEXTE: {category} | MESSAGE: {ticket_text}"
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    model.eval() 
    with torch.no_grad():
        outputs = model(**inputs)

    pred = torch.argmax(outputs.logits, dim=1).item()
    return le.inverse_transform([pred])[0]

# =========================
# 16. TESTS
# =========================
print("\nNOUVEAUX TESTS DE PREDICTION :")
print("1.", predict("Mon colis est en retard depuis 10 jours", "livraison"))
print("2.", predict("Je ne peux plus me connecter à mon compte", "technique"))
print("3.", predict("Le produit est cassé à la livraison", "reclamation"))

# =========================
# 17. GRAPHIQUE EVOLUTION TRAINING (ACCURACY + F1)
# =========================

history = trainer.state.log_history

epochs = []
eval_accuracy = []
eval_f1 = []

for log in history:
    if "eval_accuracy" in log and "eval_f1_macro" in log:
        epochs.append(log["epoch"])
        eval_accuracy.append(log["eval_accuracy"])
        eval_f1.append(log["eval_f1_macro"])

# =========================
# PLOT
# =========================
plt.figure()

plt.plot(epochs, eval_accuracy, label="Accuracy")
plt.plot(epochs, eval_f1, label="F1-score macro")

plt.title("Évolution du modèle PRIORITY")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.legend()
plt.grid(True)

plt.show()