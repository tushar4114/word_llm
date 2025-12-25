# ==============================
# LESSON 8: MODEL INFERENCE
# ==============================

import torch
import torch.nn as nn

# ==============================
# MODEL DEFINITION (same as training)
# ==============================

class WordPredictor(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        # Convert word IDs to meaning vectors
        self.embedding = nn.Embedding(vocab_size, 50)

        # Understand word order and context
        self.lstm = nn.LSTM(50, 100, batch_first=True)

        # Predict next word
        self.linear = nn.Linear(100, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        output = self.linear(hidden[-1])
        return output


# ==============================
# LOAD & PREPARE TEXT
# ==============================

file = open("essay.txt", "r")
text = file.read().lower()
file.close()

words = text.split()

# Create vocabulary
vocab = sorted(set(words))
word_to_id = {word: idx for idx, word in enumerate(vocab)}
id_to_word = {idx: word for word, idx in word_to_id.items()}

# ==============================
# LOAD TRAINED MODEL
# ==============================

model = WordPredictor(len(vocab))
model.load_state_dict(torch.load("model.pt"))
model.eval()  # IMPORTANT: inference mode

# ==============================
# USER INPUT (AT LEAST 5 WORDS)
# ==============================

input_text = "artificial intelligence is changing the"

# Tokenize input
input_words = input_text.lower().split()

# Take last 5 words only
input_words = input_words[-5:]

# Convert words to numbers
input_ids = [word_to_id[word] for word in input_words]

# Convert to tensor (add batch dimension)
input_tensor = torch.tensor([input_ids])

# ==============================
# PREDICT NEXT WORD
# ==============================

with torch.no_grad():
    output = model(input_tensor)

# Pick word with highest confidence
predicted_id = torch.argmax(output, dim=1).item()
predicted_word = id_to_word[predicted_id]

# ==============================
# OUTPUT RESULT
# ==============================

print("Input text:", input_text)
print("Predicted next word:", predicted_word)
