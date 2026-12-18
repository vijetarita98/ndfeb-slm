import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from collections import Counter

# 1. Load & prepare single property (example: hcj_kOe)
TARGET = "hcj_kOe"
train_df = pd.read_csv("train_244.csv").dropna(subset=[TARGET])
test_df = pd.read_csv("gold_test_50.csv").dropna(subset=[TARGET])

def to_text(df):
    return (
        df["composition"].fillna("") + " "
        + df["dopants"].fillna("") + " "
        + df["processing_method"].fillna("") + " "
        + df["annealing_temp_C"].fillna(-1).astype(str)
    ).str.lower().tolist()

train_texts, test_texts = to_text(train_df), to_text(test_df)

# 2. Build simple word vocabulary
counts = Counter(w for t in train_texts for w in t.split())
vocab = {"<PAD>": 0, "<UNK>": 1}
for w, c in counts.items():
    if c >= 2:
        vocab[w] = len(vocab)

MAX_LEN = 32
def encode(texts):
    arr = []
    for t in texts:
        ids = [vocab.get(w, 1) for w in t.split()[:MAX_LEN]]
        ids += [0] * (MAX_LEN - len(ids))
        arr.append(ids)
    return torch.tensor(arr, dtype=torch.long)

X_tr, y_tr = encode(train_texts), torch.tensor(train_df[TARGET].values, dtype=torch.float32)
X_te, y_te = encode(test_texts), torch.tensor(test_df[TARGET].values, dtype=torch.float32)

# 3. Bi-LSTM Model
class BiLSTMRegressor(nn.Module):
    def __init__(self, vocab_size, emb_dim=32, hidden_dim=32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        out, _ = self.lstm(self.emb(x))
        pooled = out.mean(dim=1)  # mean pooling over sequence tokens
        return self.fc(self.drop(pooled)).squeeze(-1)

model = BiLSTMRegressor(len(vocab))
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.L1Loss()  # MAE loss

loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=16, shuffle=True)
for epoch in range(40):
    model.train()
    for xb, yb in loader:
        opt.zero_grad()
        loss_fn(model(xb), yb).backward()
        opt.step()

model.eval()
with torch.no_grad():
    preds = model(X_te)
    mae = torch.abs(preds - y_te).mean().item()
print(f"Bi-LSTM [{TARGET}] Test MAE: {mae:.3f} kOe")

