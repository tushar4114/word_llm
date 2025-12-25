import torch
import torch.nn as nn
from lesson6_model import WordPredictor

# ==============================
# LOAD & PREPARE TEXT
# ==============================

file = open("essay.txt", "r")
text = file.read().lower()
file.close()

words = text.split()

vocab = sorted(set(words))
word_to_id = {word: idx for idx, word in enumerate(vocab)}

# ==============================
# CREATE TRAINING DATA
# ==============================

SEQUENCE_LENGTH = 5

X = []
y = []

for i in range(len(words) - SEQUENCE_LENGTH):
    input_words = words[i:i + SEQUENCE_LENGTH]
    target_word = words[i + SEQUENCE_LENGTH]

    X.append([word_to_id[w] for w in input_words])
    y.append(word_to_id[target_word])

X = torch.tensor(X)
y = torch.tensor(y)

# ==============================
# CREATE MODEL
# ==============================

model = WordPredictor(len(vocab))

# ==============================
# LOSS & OPTIMIZER
# ==============================

loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

# ==============================
# TRAINING LOOP
# ==============================

EPOCHS = 50

for epoch in range(EPOCHS):
    optimizer.zero_grad()

    predictions = model(X)
    loss = loss_function(predictions, y)

    loss.backward()
    optimizer.step()

    if epoch % 5 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# ==============================
# SAVE TRAINED MODEL (🔥 NEW 🔥)
# ==============================

torch.save(model.state_dict(), "model.pt")

print("\n✅ Training complete")
print("✅ Model saved as model.pt")
