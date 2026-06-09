# =========================
# 1. IMPORTS
# =========================
import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset, DataLoader

# =========================
# 2. LOAD DATA
# =========================
df = pd.read_csv("tickets.csv", encoding="latin1", engine="python", header=None)

df = df[0].str.rsplit(",", n=2, expand=True)
df.columns = ["ticket_text", "category", "priority"]
df = df.dropna().iloc[1:].reset_index(drop=True)

# =========================
# 3. LABEL ENCODING
# =========================
le = LabelEncoder()
df["label"] = le.fit_transform(df["priority"])

texts = (
    "CAT:" + df["category"].astype(str) +
    " MSG:" + df["ticket_text"].astype(str)
).values

labels = df["label"].values

# =========================
# 4. VOCAB
# =========================
from collections import Counter

max_vocab = 10000
max_len = 60

words = " ".join(texts).lower().split()
vocab = Counter(words).most_common(max_vocab - 1)

word2idx = {w: i + 1 for i, (w, _) in enumerate(vocab)}
word2idx["<PAD>"] = 0

def encode(text):
    tokens = text.lower().split()
    seq = [word2idx.get(w, 0) for w in tokens]
    seq = seq[:max_len]
    seq += [0] * (max_len - len(seq))
    return seq

X = np.array([encode(t) for t in texts])
y = labels

# =========================
# 5. SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# 6. DATASET
# =========================
class TicketDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(TicketDataset(X_train, y_train), batch_size=32, shuffle=True)
test_loader = DataLoader(TicketDataset(X_test, y_test), batch_size=32)

# =========================
# 7. MODEL (VERSION STABILISÉE)
# =========================
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.6)

        self.norm = nn.LayerNorm(hidden_dim * 2)

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.embedding(x)

        lstm_out, _ = self.lstm(x)

        # pooling MAX (meilleur que last state)
        out = torch.max(lstm_out, dim=1)[0]

        out = self.norm(out)
        out = self.dropout(out)

        return self.fc(out)

# =========================
# 8. INIT MODEL
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = LSTMClassifier(
    vocab_size=len(word2idx),
    embed_dim=256,
    hidden_dim=128,
    num_classes=len(le.classes_)
).to(device)

# =========================
# 9. LOSS + OPTIMIZER (AMÉLIORÉ)
# =========================
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=0.01
)

# scheduler pour stabiliser
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

# =========================
# 10. EARLY STOPPING
# =========================
best_f1 = 0
patience = 6
counter = 0

# =========================
# 11. TRAINING
# =========================
epochs = 60

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)

        optimizer.zero_grad()
        loss.backward()

        # gradient clipping (IMPORTANT pour LSTM)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()

        total_loss += loss.item()

    # =========================
    # EVAL
    # =========================
    model.eval()
    preds, true = [], []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)

            outputs = model(X_batch)
            pred = torch.argmax(outputs, dim=1).cpu().numpy()

            preds.extend(pred)
            true.extend(y_batch.numpy())

    acc = accuracy_score(true, preds)
    f1 = f1_score(true, preds, average="macro")

    scheduler.step(f1)

    print(f"Epoch {epoch+1}")
    print("Loss:", round(total_loss / len(train_loader), 4))
    print("Accuracy:", round(acc, 4))
    print("F1:", round(f1, 4))
    print("-" * 30)

    # =========================
    # EARLY STOPPING
    # =========================
    if f1 > best_f1:
        best_f1 = f1
        counter = 0
        torch.save(model.state_dict(), "best_lstm.pt")
    else:
        counter += 1
        if counter >= patience:
            print("Early stopping déclenché")
            break

# =========================
# 12. LOAD BEST MODEL
# =========================
model.load_state_dict(torch.load("best_lstm.pt"))
model.to(device)

# =========================
# 13. PREDICTION
# =========================
def predict(text, category):
    text = f"CAT:{category} MSG:{text}"
    seq = encode(text)
    tensor = torch.tensor([seq], dtype=torch.long).to(device)

    model.eval()
    with torch.no_grad():
        out = model(tensor)
        pred = torch.argmax(out, dim=1).item()

    return le.inverse_transform([pred])[0]