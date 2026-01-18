import torch
import torch.nn as nn
import numpy as np
import pickle
import sys 
import os
from fastapi import APIRouter, Depends, Request, HTTPException
from sqlmodel import Session
from database import get_db
from models import Comment, CommentPredict

# --- 1. SINIF TANIMLARI ---
# Pickle bu sınıfı arayacak, o yüzden burada tanımlı olmalı.

class SimpleTokenizer:
    def __init__(self, num_words=None):
        self.num_words = num_words
        self.word_index = {}
        self.index_word = {}

    def fit_on_texts(self, texts):
        pass

    def texts_to_sequences(self, texts):
        sequences = []
        for text in texts:
            words = text.lower().split()
            seq = [self.word_index[w] for w in words if w in self.word_index]
            sequences.append(seq)
        return sequences

class SentimentClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super(SentimentClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.fc1 = nn.Linear(embedding_dim, 10)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(10, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x)
        x, _ = torch.max(x, dim=1) 
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

def pad_sequences(sequences, maxlen, padding='post', value=0):
    padded_seqs = []
    for seq in sequences:
        if len(seq) > maxlen:
            if padding == 'pre':
                padded_seqs.append(seq[-maxlen:])
            else: # post
                padded_seqs.append(seq[:maxlen])
        else:
            pad_len = maxlen - len(seq)
            if padding == 'pre':
                padded_seqs.append([value] * pad_len + seq)
            else: # post
                padded_seqs.append(seq + [value] * pad_len)
    return np.array(padded_seqs)

# --- 2. MODEL YÜKLEME VE PICKLE DÜZELTMESİ ---

router = APIRouter()

MODEL_PATH = "saved_models/sentiment_model.pth"
TOKENIZER_PATH = "saved_models/tokenizer.pkl"

model = None
tokenizer = None
device = torch.device("cpu")

try:
    # --- KRİTİK DÜZELTME BAŞLANGICI ---
    # Pickle, tokenizer'ı yüklerken 'SimpleTokenizer' sınıfını '__main__' modülünde arar.
    # Uvicorn çalışırken '__main__' uvicorn'dur. Biz sınıfı oraya elle ekliyoruz.
    sys.modules['__main__'].SimpleTokenizer = SimpleTokenizer
    # --- KRİTİK DÜZELTME BİTİŞİ ---

    # Tokenizer yükle
    if os.path.exists(TOKENIZER_PATH):
        with open(TOKENIZER_PATH, "rb") as f:
            tokenizer = pickle.load(f)
    else:
        print(f"HATA: {TOKENIZER_PATH} bulunamadı!")

    # Model yükle
    if os.path.exists(MODEL_PATH) and tokenizer:
        vocab_size = len(tokenizer.word_index) + 1
        embedding_dim = 50
        
        model = SentimentClassifier(vocab_size, embedding_dim)
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        print("PyTorch model ve Tokenizer başarıyla yüklendi.")
    else:
         print(f"HATA: {MODEL_PATH} bulunamadı veya tokenizer yüklenemedi!")

except Exception as e:
    print(f"Model yüklenirken KRİTİK HATA: {e}")

# --- 3. TAHMİN FONKSİYONU ---

def predict_sentiment(text: str):
    if not model or not tokenizer:
        # Eğer model yüklenemediyse 500 hatası fırlat
        raise HTTPException(status_code=500, detail="Model server tarafında yüklenemedi. Logları kontrol edin.")
        
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=100, padding='post')
    tensor_input = torch.tensor(padded, dtype=torch.long).to(device)
    
    with torch.no_grad():
        output = model(tensor_input)
        probability = output.item()
        
    sentiment = "positive" if probability > 0.5 else "negative"
    return sentiment, probability

@router.post("/predict")
def predict_comment(request: Comment, fastapi_req: Request, db: Session = Depends(get_db)):
    sentiment, prob = predict_sentiment(request.comment)
    
    db_record = CommentPredict(
        comment=request.comment,
        sentiment=sentiment,
        key_points=f"Prob: {prob:.4f}",
        client_ip=fastapi_req.client.host
    )
    
    db.add(db_record)
    db.commit()
    db.refresh(db_record)
    
    return {"sentiment": sentiment, "probability": prob}