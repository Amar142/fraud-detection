# Credit Card Fraud Detection

## Business problem
Fraud is rare and costly. Missing it loses money; false alarms annoy genuine customers.
This app scores transactions so that risky ones can be reviewed.

## Data
[Kaggle: Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
Two days of transactions; 492 frauds in 284,807 rows. V1–V28 are anonymised PCA features.
The full file is not stored in this repository.

## Architecture
creditcard.csv → `src/data.py` (validate, de-duplicate) → `src/train.py`
(stratified split, pipeline, compare, tune, threshold, evaluate) → `models/` → `app.py`

```mermaid
flowchart LR
  A[creditcard.csv] --> B[Validate and de-duplicate]
  B --> C[Stratified split]
  C --> D[Compare and tune with CV]
  D --> E[Threshold and test]
  E --> F[Saved model]
  F --> G[Streamlit app]
```

## ML approach
- Logistic Regression, Decision Tree and Random Forest with class weights
- 3-fold stratified cross-validation, scored by PR-AUC (accuracy misleads on rare classes)
- Randomised search on the best model, including with and without engineered features
- Threshold chosen on training data; test set used for final evaluation

## Results
| Model (3-fold CV on training data) | Train PR-AUC | CV PR-AUC |
|---|---|---|
| Logistic Regression | 0.755 | 0.755 |
| Decision Tree | 0.389 | 0.327 |
| Random Forest | 1.000 | 0.824 |

Final model: Random Forest (max_depth=12, min_samples_leaf=5, 100 trees), threshold 0.748.

| Test set (56,746 rows, 95 frauds) | |
|---|---|
| Precision | 0.945 |
| Recall | 0.726 |
| F1 | 0.821 |
| PR-AUC | 0.807 |

69 frauds caught, 26 missed, 4 false alarms.

**Overfitting:** the forest fits training data far better (about 0.99) than unseen data (0.81).
Cross-validation (0.82) is close to the test score, so the CV estimate was realistic.
The engineered features (Hour, LogAmount) were tested during tuning and not selected.

**Time-based check** (trained on the earlier 80% of time, tested on the later 20%, 74 frauds):
precision 0.980, recall 0.676, PR-AUC 0.820. Settings were tuned on a random
split of the full period, so treat this as a rough check.

## Screenshots
![Prediction](assets/predict.png)
![Performance](assets/performance.png)
![Data insights](assets/insights.png)

## Exploratory analysis
See `notebooks/eda.ipynb`.

![EDA](assets/eda.png)
![Correlation](assets/correlation.png)

## Run
    pip install -r requirements.txt
    python -m src.train --data data/creditcard.csv
    streamlit run app.py

## Tests
    pip install -r requirements-dev.txt
    pytest

## Deploy on Render
Push to GitHub, then New > Web Service > connect the repository.
Build: `pip install -r requirements.txt`
Start: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

## Limitations
Only two days of data, model selection used a random split, anonymised features,
uncalibrated scores, and no monitoring for changing fraud patterns.
