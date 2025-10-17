import os, json
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# declaración de variablea
VOCAB = 10_000
MAXLEN = 200
EPOCHS = 2
BATCH = 128

print("[*] Cargando datos de IMDB...")
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB)
X_train = pad_sequences(X_train, maxlen=MAXLEN)
X_test = pad_sequences(X_test, maxlen=MAXLEN)

print("[*] Construyendo modelo...")
model = Sequential([
    Embedding(input_dim=VOCAB, output_dim=128),
    LSTM(64),
    Dropout(0.2),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()

print("[*] Entrenando...")
hist = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=EPOCHS,
    batch_size=BATCH,
    verbose=1
)

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"[+] Precisión del modelo: {acc:.2%}")

# Guardar modelo
os.makedirs("models", exist_ok=True)
model.save("models/model.keras")
with open("models/meta.json", "w") as f:
    json.dump({"vocab_size": VOCAB, "maxlen": MAXLEN, "test_accuracy": float(acc)}, f)

print("Modelo guardado en: models/model.keras y models/meta.json")
