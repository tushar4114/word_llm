import torch
import torch.nn as nn
from fastapi import FastAPI

# ==============================
# MODEL
# ==============================

class WordPredictor(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 50)
        self.lstm = nn.LSTM(50, 100, batch_first=True)
        self.linear = nn.Linear(100, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        return self.linear(hidden[-1])

# ==============================
# LOAD DATA
# ==============================

with open("essay.txt", "r") as f:
    text = f.read().lower()

words = text.split()
vocab = sorted(set(words))

word_to_id = {w: i for i, w in enumerate(vocab)}
id_to_word = {i: w for w, i in word_to_id.items()}

# ==============================
# LOAD MODEL (CPU SAFE)
# ==============================

model = WordPredictor(len(vocab))
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()

# ==============================
# FASTAPI APP
# ==============================

app = FastAPI()

@app.get("/")
def home():
    return {"status": "LLM API running"}

@app.get("/predict")
def predict(text: str):
    tokens = text.lower().split()

    if len(tokens) < 5:
        return {"error": "Provide at least 5 words"}

    tokens = tokens[-5:]

    try:
        ids = [word_to_id[w] for w in tokens]
    except KeyError:
        return {"error": "Unknown word in input"}

    x = torch.tensor([ids])

    with torch.no_grad():
        out = model(x)

    word_id = torch.argmax(out, dim=1).item()
    return {"next_word": id_to_word[word_id]}
