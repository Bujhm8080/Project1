import torch
from tqdm import tqdm
from rouge_score import rouge_scorer

def evaluate_lstm(model, val_loader, tokenizer, device='cuda'):
  
    model.eval()
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2'], use_stemmer=True)
    total_rouge1 = 0
    total_rouge2 = 0
    count = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating LSTM"):
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            for i in range(input_ids.size(0)):
      
                prompt_ids = input_ids[i]
                true_ids = labels[i]
                pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
                prompt_clean = prompt_ids[prompt_ids != pad_token_id]
                true_clean = true_ids[true_ids != pad_token_id]
                if len(prompt_clean) == 0 or len(true_clean) == 0:
                    continue
                prompt = tokenizer.decode(prompt_clean, skip_special_tokens=True)
                true_text = tokenizer.decode(true_clean, skip_special_tokens=True)
                generated = model.generate(tokenizer, prompt, max_length=50, device=device)

                if generated and true_text:
                    scores = scorer.score(true_text, generated)
                    total_rouge1 += scores['rouge1'].fmeasure
                    total_rouge2 += scores['rouge2'].fmeasure
                    count += 1

    if count > 0:
        avg_rouge1 = total_rouge1 / count
        avg_rouge2 = total_rouge2 / count
        print(f"LSTM ROUGE-1: {avg_rouge1:.4f}")
        print(f"LSTM ROUGE-2: {avg_rouge2:.4f}")
        return avg_rouge1, avg_rouge2
    else:
        print("No valid samples for evaluation")
        return 0.0, 0.0