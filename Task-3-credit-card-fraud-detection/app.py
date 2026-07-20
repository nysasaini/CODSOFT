"""
Credit Card Fraud Detection - Flask Inference App
===================================================
Loads the model trained by train_model.py and serves predictions
through a simple web form and a JSON API endpoint.

Run with:  python app.py
Then open: http://127.0.0.1:5000
"""

import os
import json
import joblib
import numpy as np
from datetime import datetime
from flask import Flask, request, jsonify, render_template_string

MODEL_DIR = "saved_model"
app = Flask(__name__)

# --- Load trained artifacts ---
with open(os.path.join(MODEL_DIR, "best_model.txt")) as f:
    BEST_MODEL_NAME = f.read().strip()

MODEL_FILES = {
    "Random Forest": "random_forest_model.pkl",
    "Decision Tree": "decision_tree_model.pkl",
    "Logistic Regression": "logistic_regression_model.pkl",
}

model = joblib.load(os.path.join(MODEL_DIR, MODEL_FILES[BEST_MODEL_NAME]))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))

with open(os.path.join(MODEL_DIR, "feature_columns.json")) as f:
    FEATURE_COLUMNS = json.load(f)

NEEDS_SCALING = BEST_MODEL_NAME == "Logistic Regression"


def haversine_distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371 * c


def build_feature_vector(payload):
    """Turn a raw transaction dict into the engineered feature vector the model expects."""
    trans_time = datetime.fromisoformat(payload["trans_date_trans_time"])
    dob = datetime.fromisoformat(payload["dob"])

    age = (trans_time - dob).days // 365
    distance_km = haversine_distance(
        float(payload["lat"]), float(payload["long"]),
        float(payload["merch_lat"]), float(payload["merch_long"])
    )

    category_enc = 0
    if payload["category"] in encoders["category"].classes_:
        category_enc = int(encoders["category"].transform([payload["category"]])[0])

    row = {
        "amt": float(payload["amt"]),
        "city_pop": float(payload["city_pop"]),
        "age": age,
        "hour": trans_time.hour,
        "day_of_week": trans_time.weekday(),
        "month": trans_time.month,
        "distance_km": distance_km,
        # Frequency features default to a small constant for unseen merchants/jobs/etc.
        # For production use, persist and reuse the frequency tables from training.
        "merchant_freq": float(payload.get("merchant_freq", 0.0001)),
        "job_freq": float(payload.get("job_freq", 0.0001)),
        "city_freq": float(payload.get("city_freq", 0.0001)),
        "state_freq": float(payload.get("state_freq", 0.01)),
        "category_enc": category_enc,
        "gender_enc": 1 if payload.get("gender", "F") == "M" else 0,
    }

    return np.array([[row[col] for col in FEATURE_COLUMNS]])


def predict(payload):
    X = build_feature_vector(payload)
    if NEEDS_SCALING:
        X = scaler.transform(X)
    proba = float(model.predict_proba(X)[0, 1])
    label = "FRAUD" if proba >= 0.5 else "LEGITIMATE"
    return label, proba


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Char-RNN Text Generator</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', system-ui, sans-serif;
            max-width: 720px;
            margin: 50px auto;
            padding: 0 20px;
            background: #0f1115;
            color: #e6e6e6;
        }
        h2 {
            font-weight: 600;
            margin-bottom: 4px;
        }
        .subtitle {
            color: #9aa0a6;
            font-size: 14px;
            margin-bottom: 30px;
        }
        .card {
            background: #1a1d24;
            border: 1px solid #2a2e37;
            border-radius: 12px;
            padding: 24px;
        }
        label {
            font-weight: 600;
            font-size: 13px;
            color: #c7cbd1;
            display: block;
            margin-top: 18px;
            margin-bottom: 6px;
        }
        input[type=text], input[type=number] {
            width: 100%;
            padding: 10px 12px;
            font-size: 14px;
            border-radius: 8px;
            border: 1px solid #343842;
            background: #12141a;
            color: #e6e6e6;
        }
        input[type=range] {
            width: 100%;
        }
        .temp-row {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .temp-value {
            font-weight: 600;
            color: #7dd3fc;
            min-width: 36px;
            text-align: right;
        }
        button {
            margin-top: 22px;
            width: 100%;
            padding: 12px;
            font-size: 15px;
            font-weight: 600;
            border: none;
            border-radius: 8px;
            background: #4f8cff;
            color: white;
            cursor: pointer;
            transition: background 0.15s ease;
        }
        button:hover { background: #3d76e0; }
        button:disabled { background: #3a3f4b; cursor: not-allowed; }

        .output-box {
            margin-top: 24px;
            padding: 18px;
            background: #12141a;
            border: 1px solid #2a2e37;
            border-radius: 10px;
            white-space: pre-wrap;
            line-height: 1.6;
            font-size: 14.5px;
            color: #d8dce2;
        }
        .output-label {
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #7dd3fc;
            font-weight: 700;
            margin-bottom: 8px;
        }
        .hint {
            font-size: 12px;
            color: #767c87;
            margin-top: 4px;
        }
        #loading {
            display: none;
            margin-top: 16px;
            font-size: 13px;
            color: #9aa0a6;
        }
    </style>
</head>
<body>
    <h2>Character-Level RNN Text Generator</h2>
    <div class="subtitle">Trained on research abstract text — generates new text one character at a time</div>

    <div class="card">
        <form method="POST" id="genForm" onsubmit="showLoading()">
            <label>Seed text</label>
            <input type="text" name="seed" value="{{ seed }}" placeholder="Start the generation with a phrase...">
            <div class="hint">The model continues writing from this text</div>

            <label>Number of characters to generate</label>
            <input type="number" name="num_chars" value="{{ num_chars }}" min="50" max="2000">

            <label>Temperature</label>
            <div class="temp-row">
                <input type="range" name="temperature" min="0.2" max="1.5" step="0.1"
                       value="{{ temperature }}" oninput="document.getElementById('tempVal').innerText = this.value">
                <span class="temp-value" id="tempVal">{{ temperature }}</span>
            </div>
            <div class="hint">Lower = safer & repetitive · Higher = more random & creative</div>

            <button type="submit" id="genBtn">Generate Text</button>
            <div id="loading">Generating...</div>
        </form>
    </div>

    {% if output %}
    <div class="output-box">
        <div class="output-label">Generated Output</div>
        {{ output }}
    </div>
    {% endif %}

    <script>
        function showLoading() {
            document.getElementById('genBtn').disabled = true;
            document.getElementById('genBtn').innerText = "Generating...";
            document.getElementById('loading').style.display = 'block';
        }
    </script>
</body>
</html>
"""