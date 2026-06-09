# =========================
# 1. IMPORTS
# =========================
import pandas as pd
import numpy as np
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score, f1_score

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# =========================
# 2. LOAD DATA
# =========================
df = pd.read_csv(
    "tickets.csv",
    encoding="latin1",
    engine="python",
    header=None
)

df[0] = df[0].astype(str)
df = df[0].str.rsplit(",", n=2, expand=True)
df.columns = ["ticket_text", "category", "priority"]

df = df.replace('"', '', regex=True)
df = df.dropna()
df = df.iloc[1:].reset_index(drop=True)

print("Dataset shape:", df.shape)

# =========================
# 3. LABEL ENCODING (CATEGORY)
# =========================
le_category = LabelEncoder()
df["label"] = le_category.fit_transform(df["category"])

print("\nMapping catégories :")
print(dict(zip(le_category.classes_, le_category.transform(le_category.classes_))))

# =========================
# 4. INPUT TEXT
# =========================
# Ici on utilise uniquement le message
df["input_text"] = df["ticket_text"].astype(str)

# =========================
# 5. TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    df["input_text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# =========================
# 6. TOKENIZER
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
# 7. DATASET CLASS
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
# 8. MODEL
# =========================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(le_category.classes_)
).to(device)

# =========================
# 9. METRICS
# =========================
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")

    return {
        "accuracy": acc,
        "f1_macro": f1
    }

# =========================
# 10. TRAINING ARGS
# =========================
training_args = TrainingArguments(
    output_dir="./category_model",
    num_train_epochs=5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=3e-5,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    logging_dir="./logs"
)

# =========================
# 11. TRAINER
# =========================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)

# =========================
# 12. TRAINING
# =========================
print("\nDébut entraînement catégorie...")
trainer.train()

# =========================
# 13. EVALUATION
# =========================
results = trainer.evaluate()
print("\nRésultats :", results)

preds = trainer.predict(test_dataset)
y_pred = np.argmax(preds.predictions, axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le_category.classes_))

# =========================
# 14. PREDICTION FUNCTION
# =========================
def predict_category(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    model.eval()

    with torch.no_grad():
        outputs = model(**inputs)

    pred = torch.argmax(outputs.logits, dim=1).item()

    return le_category.inverse_transform([pred])[0]

# =========================
# 15. TESTS
# =========================
print("\nTESTS :")
print("1.", predict_category("Mon colis est en retard depuis 10 jours"))
print("2.", predict_category("Je ne peux plus me connecter à mon compte"))
print("3.", predict_category("Le produit est cassé à la livraison"))