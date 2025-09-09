import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
from rouge import Rouge
import torch.optim as optim
from tqdm import tqdm
from rouge_score import rouge_scorer

class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim,num_layers, dropout=0.3):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers, 
                           batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden=None):
       
        x = self.embedding(x)  # (B, L, E)
        lstm_out, hidden = self.lstm(x, hidden)  # (B, L, H)
        logits = self.fc(self.dropout(lstm_out))  # (B, L, V)
        return logits, hidden

    def generate(self, tokenizer, prompt, max_length=50, device='cpu'):
        self.eval()
        with torch.no_grad():
            
            if isinstance(prompt, str):
                tokens = tokenizer(prompt.lower(), 
                                 truncation=True, 
                                 max_length=max_length//2, 
                                 add_special_tokens=False,
                                 return_tensors='pt')['input_ids'].to(device)
            else:
                tokens = torch.tensor([prompt], dtype=torch.long, device=device)
            
            generated = tokens.clone()
            for _ in range(max_length - tokens.size(1)):
                logits, _ = self.forward(generated)
                next_token_logits = logits[:, -1, :]
                if hasattr(tokenizer, 'pad_token_id') and tokenizer.pad_token_id is not None:
                    next_token_logits[:, tokenizer.pad_token_id] = float('-inf')
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=1)
                if hasattr(tokenizer, 'eos_token_id') and next_token.item() == tokenizer.eos_token_id:
                    break

            return tokenizer.decode(generated[0], skip_special_tokens=True)