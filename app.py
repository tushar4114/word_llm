import torch
import torch.nn as nn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

# --------------------
# Model definition
# --------------------
class WordPredictor(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 50)
        self.lstm = nn.LSTM(50, 100, batch_first=True)
        self.linear = nn.Linear(100, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        _, (h, _) = self.lstm(x)
        return self.linear(h[-1])


# --------------------
# Load data
# --------------------
text = open("essay.txt").read().lower()
words = text.split()
vocab = sorted(set(words))

word_to_id = {w: i for i, w in enumerate(vocab)}
id_to_word = {i: w for w, i in word_to_id.items()}

model = WordPredictor(len(vocab))
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()

# --------------------
# FastAPI app
# --------------------
app = FastAPI()
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/predict")
def predict(text: str):
    tokens = text.lower().split()
    if len(tokens) < 5:
        return {"error": "Enter at least 5 words"}

    tokens = tokens[-5:]
    ids = [word_to_id.get(w, 0) for w in tokens]

    x = torch.tensor([ids])
    with torch.no_grad():
        out = model(x)

    next_word = id_to_word[torch.argmax(out).item()]
    return {"prediction": next_word}
