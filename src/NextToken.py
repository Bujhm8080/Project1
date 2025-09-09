from torch.utils.data import Dataset
import torch

class NextTokenTokenizersDataset(Dataset):
 
    def __init__(self, texts, tokenizer, max_length=20):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        for text in texts:

            try:
                enc = tokenizer(
                    text,
                    truncation=True,
                    max_length=max_length,
                    add_special_tokens=False
                )
                input_ids = enc['input_ids']
            except Exception:
                input_ids = tokenizer.encode(text, add_special_tokens=False)
            
            if len(input_ids) <= 1:
                continue
            if len(input_ids) > max_length:
                input_ids = input_ids[:max_length]
            self.examples.append(input_ids)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        tokens = self.examples[idx]
        x = tokens[:-1]
        y = tokens[1:]

        target_len = self.max_length - 1  
        if len(x) < target_len:
            pad_len = target_len - len(x)
            x = x + [0] * pad_len
            y = y + [0] * pad_len

        return {
            'input_ids': torch.tensor(x, dtype=torch.long),
            'labels': torch.tensor(y, dtype=torch.long)
        }