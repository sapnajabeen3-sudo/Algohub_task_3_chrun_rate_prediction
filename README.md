# Customer Churn Prediction — Streamlit App

Predicts whether a telecom customer is likely to churn using a trained
Logistic Regression model.

## Files
- `app.py` — the Streamlit application
- `logistic_regression_model.pkl` — trained model
- `scaler.pkl` — fitted StandardScaler
- `feature_columns.pkl` — exact feature order used at training time
- `requirements.txt` — Python dependencies

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this whole folder (all 5 files above) to a public GitHub repository.
2. Go to https://share.streamlit.io and click **New app**.
3. Select your repository and set the main file path to `app.py`.
4. Click **Deploy**. Streamlit Cloud will install `requirements.txt`
   automatically and launch the app.

**Important:** the three `.pkl` files must sit in the same folder as
`app.py` — the app loads them using a path relative to the script, so
this works both locally and on Streamlit Cloud without any changes.

## Model performance (from training)
| Metric    | Score |
|-----------|-------|
| Accuracy  | 80%   |
| Precision | 66%   |
| Recall    | 53%   |
| F1 Score  | 59%   |
| ROC-AUC   | 84%   |
