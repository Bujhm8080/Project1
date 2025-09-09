import pandas as pd
import os
import re
from nltk.tokenize import TweetTokenizer

def load_file():
    if not os.path.exists("data/raw_dataset.csv"):
        
        import requests
        
        response = requests.get("https://code.s3.yandex.net/deep-learning/tweets.txt")
        tweets = response.text.strip().split('\n')
        df = pd.DataFrame({'text': tweets})
        df = df[df['text'].str.strip() != '']
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/raw_dataset.csv", index=False)
        return df
    else:
        return pd.read_csv("data/raw_dataset.csv")
    
def processed_data(df):
    df['text'] = df['text'].apply(lambda x: re.sub(r'\s+', ' ', x.strip().lower()))
    df['text'] = df['text'].apply(lambda x: re.sub(r'@[A-Za-z0-9_]+', '', x))
    df['text'] = df['text'].apply(lambda x: re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', x))
    df['text'] = df['text'].apply(lambda x: re.sub(r'[^\w\s]', '', x))
    df['text'] = df['text'].apply(lambda x: ' '.join([word for word in x.split() if 1 <= len(word) <= 20]))
    df['text'] = df['text'].str.strip()
    df['text'] = df['text'].apply(lambda x: re.sub(r'\s+', ' ', x))

    df = df[df['text'].str.len() > 0]
    df.to_csv("data/dataset_processed.csv", index=False)

    return df

### элементарная токенизация
def tokenizer_simple(df):
    if not os.path.exists("data/token_simple.csv"):   
        token = df['text'].str.split()
        token.to_csv("data/token_simple.csv", index=False)
        return token
    else:
        return pd.read_csv("data/token_simple.csv")

def tweet_tokenizer_processed(df):
    
    tokenizer = TweetTokenizer(
    preserve_case=False,     # сохранить регистр
    reduce_len=True,       # не сокращать повторяющиеся буквы
    strip_handles=True     # не удалять @упоминания
    )
    token = df['text'].apply(lambda x: tokenizer.tokenize(x))
    token.to_csv("data/token_tweet.csv", index=False)
    return token
  


def create_vocabulary(token_series):
 
    all_tokens = []
    for tokens in token_series:
        if isinstance(tokens, list):
            all_tokens.extend(tokens)
        else:
            all_tokens.extend(str(tokens).split())
    
  
    unique_tokens = list(set(all_tokens))
    
    # Создаем словарь word -> index
    word_to_idx = {}
    word_to_idx['<PAD>'] = 0
    word_to_idx['<UNK>'] = 1
    word_to_idx['<START>'] = 2
    word_to_idx['<END>'] = 3
    
    for i, token in enumerate(sorted(unique_tokens)):
        word_to_idx[token] = i + 4
    
    # Создаем обратный словарь index -> word
    idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    
    return word_to_idx, idx_to_word