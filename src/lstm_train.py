
import torch
import torch.nn as nn
from tqdm import tqdm
import os
from src.lstm_model import LSTMModel
from src.evaluation_lstm import evaluate_lstm


def train_lstm_model(train_loader, val_loader, epochs, tokenizer,embed_dim, hidden_dim, num_layers, device='cuda'):
    vocab_size = tokenizer.vocab_size
    model = LSTMModel(vocab_size, embed_dim, hidden_dim, num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
    
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            logits, _ = model(input_ids)
            loss = criterion(logits.view(-1, vocab_size), labels.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")
        
        # Валидация каждые 2 эпохи
        if (epoch + 1) % 2 == 0:
            print(f"\n--- Валидация после эпохи {epoch+1} ---")
            rouge1, rouge2 = evaluate_lstm(model, val_loader, tokenizer, device)
            print(f"Validation ROUGE-1: {rouge1:.4f}, ROUGE-2: {rouge2:.4f}\n")
        
        scheduler.step()

    # Создаем папку models если не существует
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/lstm_model.pth")
    print("Модель сохранена: models/lstm_model.pth")
    return model