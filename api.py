from flask import Flask, request, jsonify
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow import keras
import json, re, os
from googletrans import Translator

# Traductor
translator = Translator()

# Cargar modelo y metadatos
model = keras.models.load_model("models/model.keras")
meta = json.load(open("models/meta.json"))

VOCAB = meta["vocab_size"]
MAXLEN = meta["maxlen"]
INDEX_FROM = 3
START_TOKEN = 1
OOV_TOKEN = 2
word_index = imdb.get_word_index()

def normalize(text: str):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"n['’]t\b", " n't", text)
    return text.split()

def encode_text(text: str, vocab_size=VOCAB, maxlen=MAXLEN):
    tokens = [START_TOKEN]
    for tok in normalize(text):
        idx = word_index.get(tok, OOV_TOKEN) + INDEX_FROM
        if idx >= vocab_size:
            idx = OOV_TOKEN
        tokens.append(idx)
    return pad_sequences([tokens], maxlen=maxlen)

# Iniciar Flask
app = Flask(__name__)

def translate_to_en(text):
    return translator.translate(text, src='es', dest='en').text

@app.post("/predict")
def predict():
    data = request.get_json(force=True, silent=True) or {}
    text = data.get("text", "")
    if not text.strip():
        return jsonify({"error": "El texto es requerido"}), 400

    text_en = translate_to_en(text)
    X = encode_text(text_en)
    prob = float(model.predict(X, verbose=0)[0, 0])
    label = "positiva" if prob > 0.5 else "negativa"
    return jsonify({"label": label, "probabilidad": prob})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
