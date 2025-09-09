import pandas as pd
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
import torch

class TextDataSet(Dataset):
    def __init__(self, texts, labels, word_to_idx, max_len=50):
        self.texts = texts
        self.labels = labels
        self.word_to_idx = word_to_idx
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)
        
    def __getitem__(self, idx):
        text = self.texts.iloc[idx]
        label = self.labels.iloc[idx]
        
        # Преобразуем токены в индексы
        text_idx = [self.word_to_idx.get(w, 1) for w in text[:self.max_len]]
        label_idx = [self.word_to_idx.get(w, 1) for w in label[:self.max_len]]
        
        # Паддинг
        text_idx += [0] * (self.max_len - len(text_idx))
        label_idx += [0] * (self.max_len - len(label_idx))
        
        return {
            'texts': torch.tensor(text_idx, dtype=torch.long),
            'labels': torch.tensor(label_idx, dtype=torch.long)
        }