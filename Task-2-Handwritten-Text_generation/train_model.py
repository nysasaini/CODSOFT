# train_model.py
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Input
import pickle
import os

# ---------------------------
# 1. Load dataset
# ---------------------------
DATA_PATH = "dataset/research_abstracts.txt"
SAVE_DIR = "saved_model"
SEQ_LENGTH = 100
BATCH_SIZE = 64
EPOCHS = 15          # was 50
EMBEDDING_DIM = 128  # was 256
RNN_UNITS = 256      # was 512

with open(DATA_PATH, "r", encoding="utf-8") as f:
    text = f.read()

print(f"Total characters in dataset: {len(text)}")

# ---------------------------
# 2. Build vocabulary
# ---------------------------
vocab = sorted(set(text))
char2idx = {ch: i for i, ch in enumerate(vocab)}
idx2char = {i: ch for i, ch in enumerate(vocab)}
vocab_size = len(vocab)

print(f"Unique characters (vocab size): {vocab_size}")

text_as_int = np.array([char2idx[ch] for ch in text])

# ---------------------------
# 3. Create OVERLAPPING input/target sequences
# (sliding window, shift by 1 character -> way more training examples)
# ---------------------------
X, y = [], []
for i in range(0, len(text_as_int) - SEQ_LENGTH):
    X.append(text_as_int[i:i + SEQ_LENGTH])
    y.append(text_as_int[i + SEQ_LENGTH])

X = np.array(X)
y = np.array(y)

print(f"Total training sequences: {len(X)}")
print(f"X shape: {X.shape}, y shape: {y.shape}")

# ---------------------------
# 4. Build the model (non-stateful, simpler & more flexible)
# ---------------------------
def build_model(vocab_size, embedding_dim, rnn_units):
    model = Sequential([
        Input(shape=(None,)),
        Embedding(vocab_size, embedding_dim),
        LSTM(rnn_units, return_sequences=False, recurrent_initializer="glorot_uniform"),
        Dense(vocab_size, activation="softmax")
    ])
    return model

model = build_model(vocab_size, EMBEDDING_DIM, RNN_UNITS)
model.summary()

# ---------------------------
# 5. Compile
# ---------------------------
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ---------------------------
# 6. Train
# ---------------------------
history = model.fit(
    X, y,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.1
)

# ---------------------------
# 7. Save model + vocab mappings
# ---------------------------
os.makedirs(SAVE_DIR, exist_ok=True)

model.save(os.path.join(SAVE_DIR, "char_rnn_model.keras"))

with open(os.path.join(SAVE_DIR, "char_mappings.pkl"), "wb") as f:
    pickle.dump({"char2idx": char2idx, "idx2char": idx2char, "vocab_size": vocab_size, "seq_length": SEQ_LENGTH}, f)

print(f"\nTraining complete. Model and mappings saved to '{SAVE_DIR}/'")