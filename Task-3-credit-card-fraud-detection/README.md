# Task 3 — Credit Card Fraud Detection

Detects fraudulent credit card transactions using Logistic Regression,
Decision Tree, and Random Forest classifiers, then serves the best one
through a small Flask app.

## Project structure
```
Task-3-credit-card-fraud-detection/
├── dataset/              # put fraudTrain.csv / fraudTest.csv here
├── saved_model/          # created automatically after training
├── train_model.py        # loads data, engineers features, trains & compares models
├── app.py                # Flask app that serves predictions with the best model
├── requirements.txt
└── README.md
```

## Dataset
This code is built for the Kaggle **"Credit Card Transactions Fraud
Detection Dataset"** (search Kaggle for `fraudTrain.csv fraudTest.csv`,
by user kartik2112). Expected columns:

`trans_date_trans_time, cc_num, merchant, category, amt, first, last,
gender, street, city, state, zip, lat, long, city_pop, job, dob,
trans_num, unix_time, merch_lat, merch_long, is_fraud`

Drop the CSV(s) into `dataset/`. You already have `fraudTest.csv` there —
that alone is enough; the script will split it into train/test internally.
If you also add `fraudTrain.csv`, the script combines both before splitting,
which gives more data to learn from.

## Step-by-step

### 1. Set up the environment
```bash
cd Task-3-credit-card-fraud-detection
python -m venv venv
source venv/bin/activate      # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 2. Add the dataset
Place `fraudTest.csv` (and optionally `fraudTrain.csv`) inside `dataset/`.

### 3. Train the models
```bash
python train_model.py
```
This will:
- Load and combine the CSV(s)
- **Engineer features**: transaction hour/day/month, cardholder age at
  time of transaction, geographic distance between cardholder and
  merchant (haversine formula), frequency-encoded merchant/job/city/state,
  encoded category and gender
- Split into train/test (80/20, stratified so the rare fraud class is
  represented in both)
- Train **Logistic Regression** (scaled features, `class_weight="balanced"`
  to counter the severe class imbalance), **Decision Tree**, and
  **Random Forest** (also balanced)
- Print accuracy, precision, recall, F1, ROC-AUC, and a confusion matrix
  for each model — for fraud detection, **recall and F1 matter more than
  raw accuracy**, since a model that predicts "legit" for everything
  scores ~99% accuracy but catches zero fraud
- Save to `saved_model/`:
  - all three trained models (`.pkl`)
  - the fitted `scaler.pkl` and `encoders.pkl`
  - `feature_columns.json`, `metrics.json`, `best_model.txt`
  - comparison charts: `model_comparison.png`, `roc_curves.png`,
    `confusion_matrix_best.png`, `feature_importance.png`

### 4. Serve predictions
```bash
python app.py
```
Open `http://127.0.0.1:5000` for a simple web form, or POST JSON to
`/predict`:
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "amt": 120.50, "city_pop": 50000, "category": "grocery_pos", "gender": "F",
    "trans_date_trans_time": "2023-06-15T14:30:00", "dob": "1985-03-20",
    "lat": 40.7128, "long": -74.0060, "merch_lat": 40.73, "merch_long": -74.02
  }'
```
Response:
```json
{"prediction": "LEGITIMATE", "fraud_probability": 0.0123}
```

## Notes on the class-imbalance problem
Real fraud datasets are typically >99% legitimate transactions, so:
- All three models use `class_weight="balanced"` instead of plain accuracy
  optimization, which pushes them to actually try to catch the minority
  (fraud) class rather than ignoring it.
- Evaluation focuses on **precision/recall/F1/ROC-AUC**, not accuracy.
- If you want to push recall further, `requirements.txt` includes
  `imbalanced-learn` — you can swap in `SMOTE` oversampling on the
  training set before fitting the models.

## Extending this
- Swap in `imblearn.over_sampling.SMOTE` for oversampling
- Try `XGBoost` / `LightGBM` for typically stronger performance on
  tabular fraud data
- Persist and reuse the exact frequency-encoding tables from training
  in `app.py` (currently it defaults unseen merchants/jobs to a small
  constant — noted in the code)
- Add threshold tuning: the default 0.5 cutoff in `app.py` can be
  lowered to trade precision for recall, which is often desirable in
  fraud detection where missing fraud is costlier than a false alarm
