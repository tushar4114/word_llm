import torch
import torch.nn as nn
 
class WordPredictor(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, 50)
        self.lstm = nn.LSTM(50, 100, batch_first=True)
        self.linear = nn.Linear(100, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        output = self.linear(hidden[-1])
        return output

        
