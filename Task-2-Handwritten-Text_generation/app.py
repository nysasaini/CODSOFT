# app.py
import numpy as np
import tensorflow as tf
import pickle
import os
from flask import Flask, request, jsonify, render_template_string

SAVE_DIR = "saved_model"
MODEL_PATH = os.path.join(SAVE_DIR, "char_rnn_model.keras")
MAPPINGS_PATH = os.path.join(SAVE_DIR, "char_mappings.pkl")

# ---------------------------
# 1. Load model + mappings
# ---------------------------
print("Loading model and character mappings...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(MAPPINGS_PATH, "rb") as f:
    mappings = pickle.load(f)

char2idx = mappings["char2idx"]
idx2char = mappings["idx2char"]
vocab_size = mappings["vocab_size"]
seq_length = mappings["seq_length"]

print("Model and mappings loaded successfully.")

# ---------------------------
# 2. Text generation function
# ---------------------------
def generate_text(seed_text, num_chars=300, temperature=1.0):
    """
    Generates text character-by-character starting from seed_text.
    - seed_text: starting string (should ideally be >= seq_length chars, but we pad/handle shorter ones)
    - num_chars: how many new characters to generate
    - temperature: controls randomness. <1.0 = more predictable/repetitive, >1.0 = more random/creative
    """
    # Filter out characters not in vocab (avoid KeyError)
    seed_text = "".join([ch for ch in seed_text if ch in char2idx])
    if len(seed_text) == 0:
        seed_text = "The"  # fallback seed

    generated = seed_text

    for _ in range(num_chars):
        # Use the last `seq_length` characters as input (pad if shorter)
        input_seq = generated[-seq_length:]
        input_encoded = [char2idx[ch] for ch in input_seq]
        input_encoded = np.array([input_encoded])  # shape (1, len)

        predictions = model.predict(input_encoded, verbose=0)[0]  # shape (vocab_size,)

        # Apply temperature scaling
        predictions = np.log(predictions + 1e-8) / temperature
        exp_preds = np.exp(predictions)
        probs = exp_preds / np.sum(exp_preds)

        next_idx = np.random.choice(len(probs), p=probs)
        next_char = idx2char[next_idx]

        generated += next_char

    return generated

# ---------------------------
# 3. Flask app
# ---------------------------
app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Char-RNN Text Generator</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 700px; margin: 40px auto; padding: 0 20px; }
        textarea { width: 100%; height: 80px; font-size: 14px; }
        input[type=text] { width: 100%; padding: 8px; font-size: 14px; }
        button { padding: 10px 20px; margin-top: 10px; font-size: 14px; cursor: pointer; }
        .output { margin-top: 20px; padding: 15px; background: #f4f4f4; white-space: pre-wrap; border-radius: 5px; }
        label { font-weight: bold; margin-top: 15px; display: block; }
    </style>
</head>
<body>
    <h2>Character-Level RNN Text Generator</h2>
    <form method="POST">
        <label>Seed text:</label>
        <input type="text" name="seed" value="{{ seed }}">

        <label>Number of characters to generate:</label>
        <input type="text" name="num_chars" value="{{ num_chars }}">

        <label>Temperature (0.2 = safe/repetitive, 1.0 = balanced, 1.5 = creative/chaotic):</label>
        <input type="text" name="temperature" value="{{ temperature }}">

        <button type="submit">Generate</button>
    </form>

    {% if output %}
    <div class="output"><strong>Generated text:</strong><br><br>{{ output }}</div>
    {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    output = None
    seed = "Recently"
    num_chars = 300
    temperature = 1.0

    if request.method == "POST":
        seed = request.form.get("seed", "Recently")
        num_chars = int(request.form.get("num_chars", 300))
        temperature = float(request.form.get("temperature", 1.0))
        output = generate_text(seed, num_chars=num_chars, temperature=temperature)

    return render_template_string(HTML_TEMPLATE, output=output, seed=seed, num_chars=num_chars, temperature=temperature)

@app.route("/api/generate", methods=["POST"])
def api_generate():
    data = request.get_json()
    seed = data.get("seed", "Recently")
    num_chars = int(data.get("num_chars", 300))
    temperature = float(data.get("temperature", 1.0))

    result = generate_text(seed, num_chars=num_chars, temperature=temperature)
    return jsonify({"seed": seed, "generated_text": result})

if __name__ == "__main__":
    app.run(debug=True, port=5000)