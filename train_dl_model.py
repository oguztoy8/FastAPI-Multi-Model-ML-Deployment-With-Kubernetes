import pandas as pd
import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from collections import Counter

# --- YARDIMCI SINIFLAR (Tokenizer & Padding) ---
class SimpleTokenizer:
    def __init__(self, num_words=None):
        self.num_words = num_words
        self.word_index = {}
        self.index_word = {}

    def fit_on_texts(self, texts):
        all_words = []
        for text in texts:
            words = text.lower().split()
            all_words.extend(words)
        
        count = Counter(all_words)
        most_common = count.most_common(self.num_words - 1 if self.num_words else None)
        
        self.word_index = {word: i + 1 for i, (word, _) in enumerate(most_common)}
        self.index_word = {i: word for word, i in self.word_index.items()}

    def texts_to_sequences(self, texts):
        sequences = []
        for text in texts:
            words = text.lower().split()
            seq = [self.word_index[w] for w in words if w in self.word_index]
            sequences.append(seq)
        return sequences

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

# --- MODEL TANIMI (PyTorch) ---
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

# --- ANA AKIŞ ---

filepath_dict = {'yelp':   '/home/train/mlops/11/datasets/sentiment_labeled_sentences/yelp_labelled.txt',
                 'amazon': '/home/train/mlops/11/datasets/sentiment_labeled_sentences/amazon_cells_labelled.txt',
                 'imdb':   '/home/train/mlops/11/datasets/sentiment_labeled_sentences/imdb_labelled.txt'}

# Veri Yükleme
df_list = []
for source, filepath in filepath_dict.items():
    if os.path.exists(filepath):
        df = pd.read_csv(filepath, names=['sentence', 'label'], sep='\t')
        df['source'] = source
        df_list.append(df)
    else:
        print(f"Uyarı: {filepath} bulunamadı.")

if not df_list:
    raise FileNotFoundError("Hiçbir veri dosyası bulunamadı.")

df = pd.concat(df_list)

df_yelp = df[df['source'] == 'yelp']
sentences = df_yelp['sentence'].values
y = df_yelp['label'].values

# Train/Test Split
sentences_train, sentences_test, y_train, y_test = train_test_split(
    sentences, y, test_size=0.25, random_state=1000)

# --- EĞİTİM SÜRECİ ---

print("Eğitim başlıyor...")

# 1. Tokenization
tokenizer = SimpleTokenizer(num_words=5000)
tokenizer.fit_on_texts(sentences_train)

X_train = tokenizer.texts_to_sequences(sentences_train)
X_test = tokenizer.texts_to_sequences(sentences_test)

vocab_size = len(tokenizer.word_index) + 1 

# 2. Padding
maxlen = 100
X_train = pad_sequences(X_train, maxlen=maxlen, padding='post')
X_test = pad_sequences(X_test, maxlen=maxlen, padding='post')

# 3. PyTorch Tensorlarına Çevirme
X_train_torch = torch.tensor(X_train, dtype=torch.long)
y_train_torch = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
X_test_torch = torch.tensor(X_test, dtype=torch.long)
y_test_torch = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

# 4. DataLoader Hazırlığı
batch_size = 10
train_dataset = TensorDataset(X_train_torch, y_train_torch)
test_dataset = TensorDataset(X_test_torch, y_test_torch)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 5. Model Kurulumu
embedding_dim = 50
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model = SentimentClassifier(vocab_size, embedding_dim).to(device)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 6. Eğitim Döngüsü
epochs = 50

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct_train = 0
    total_train = 0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        predicted = (outputs > 0.5).float()
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
        
    epoch_acc = correct_train / total_train
    # İlerleme durumunu görmek için isteğe bağlı print açılabilir:
    # print(f"Epoch {epoch+1}/{epochs} - Acc: {epoch_acc:.4f}")

# 7. Değerlendirme
model.eval()
correct_test = 0
total_test = 0
test_loss = 0.0

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        test_loss += loss.item()
        predicted = (outputs > 0.5).float()
        total_test += labels.size(0)
        correct_test += (predicted == labels).sum().item()

final_train_acc = epoch_acc
final_test_acc = correct_test / total_test

print("Training Accuracy: {:.4f}".format(final_train_acc))
print("Testing Accuracy:  {:.4f}".format(final_test_acc))

# -----------------------------------------------------------
# MODEL VE TOKENIZER KAYDETME (LOCAL)
# -----------------------------------------------------------

# Klasör yoksa oluştur
save_dir = "saved_models"
os.makedirs(save_dir, exist_ok=True)

# 1. Tokenizer'ı kaydetme (saved_models/tokenizer.pkl)
tokenizer_path = os.path.join(save_dir, "tokenizer.pkl")
with open(tokenizer_path, "wb") as f:
    pickle.dump(tokenizer, f)
print(f"Tokenizer kaydedildi: {tokenizer_path}")

# 2. Modeli kaydetme (saved_models/sentiment_model.pth)
model_path = os.path.join(save_dir, "sentiment_model.pth")
torch.save(model.state_dict(), model_path)
print(f"Model ağırlıkları kaydedildi: {model_path}")

# Tahmin Testi
model.eval()
test_sample = X_test_torch[:1].to(device)
with torch.no_grad():
    prediction = model(test_sample)

print("Tahmin sonucu:", prediction.cpu().numpy())