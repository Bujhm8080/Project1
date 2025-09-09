from transformers import pipeline
from rouge_score import rouge_scorer
from tqdm import tqdm

def evaluate_transformer(val_loader, tokenizer, device='cuda', max_examples=50):
 
    # 1. Загружаем модель
    generator = pipeline(
        "text-generation",
        model="distilgpt2",
        device=0 if device == "cuda" else -1,
        torch_dtype="auto",
        pad_token_id=tokenizer.eos_token_id,
        return_full_text=False 
    )

    
    prompts = []
    true_texts = []

    for batch in val_loader:
        input_ids = batch['input_ids']
        labels = batch['labels']
        
        for i in range(input_ids.size(0)):
            if len(prompts) >= max_examples:
                break
                
           
            pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            
         
            input_clean = input_ids[i][input_ids[i] != pad_token_id]
            labels_clean = labels[i][labels[i] != pad_token_id]
            
            if len(input_clean) < 2 or len(labels_clean) < 1:
                continue

           
            prompt = tokenizer.decode(input_clean, skip_special_tokens=True)
            true_continuation = tokenizer.decode(labels_clean, skip_special_tokens=True)

            prompts.append(prompt)
            true_texts.append(true_continuation)

        if len(prompts) >= max_examples:
            break

    if not prompts:
        print("Нет данных для оценки transformer.")
        return 0.0, 0.0

    
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2'], use_stemmer=True)
    total_r1 = 0.0
    total_r2 = 0.0
    examples_shown = 0

    print(f"\n Оценка DistilGPT-2 на {len(prompts)} примерах...")
    print("="*80)

    for i, (prompt, true) in enumerate(tqdm(list(zip(prompts, true_texts)), desc="DistilGPT-2")):
        try:
            
            outputs = generator(
                prompt, 
                max_new_tokens=30,
                do_sample=True,
                
                top_p=0.9,
                repetition_penalty=1.1
            )
            
            generated = outputs[0]['generated_text'] if isinstance(outputs[0], dict) else outputs[0]
            
            # Оценка качества
            scores = scorer.score(true, generated)
            total_r1 += scores['rouge1'].fmeasure
            total_r2 += scores['rouge2'].fmeasure
            
            
            if examples_shown < 3:
                print(f"\n Пример {examples_shown + 1}:")
                print(f"Prompt:    '{prompt[:100]}{'...' if len(prompt) > 100 else ''}'")
                print(f"True:      '{true}'")
                print(f"Generated: '{generated}'")
                print(f"ROUGE-1: {scores['rouge1'].fmeasure:.3f}, ROUGE-2: {scores['rouge2'].fmeasure:.3f}")
                print("-" * 40)
                examples_shown += 1
                
        except Exception as e:
            print(f"Ошибка на примере {i}: {e}")
            continue

   
    count = len(prompts)
    avg_r1 = total_r1 / count if count > 0 else 0
    avg_r2 = total_r2 / count if count > 0 else 0

    print(f"\n DistilGPT-2 Results:")
    print(f"ROUGE-1: {avg_r1:.4f}")
    print(f"ROUGE-2: {avg_r2:.4f}")

    return avg_r1, avg_r2