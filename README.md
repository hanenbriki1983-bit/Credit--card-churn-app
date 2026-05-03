# Credit Card Churn Predictor

This project predicts whether a credit-card customer is likely to churn using a trained `RandomForest` model.

## Project Structure

- `data/creditcardchurn-eda-ml-busines.ipynb`: EDA + model training notebook
- `data/model.pkl`: saved model bundle (`model_name`, `model`, `columns`)
- `data/sample_customer.json`: sample input payload
- `predict.py`: reusable prediction logic + CLI predictor
- `app.py`: Flask API (`/health`, `/predict`)
- `streamlit_app.py`: Streamlit web app UI

## Requirements

Install dependencies:

```bash
pip install flask streamlit pandas scikit-learn joblib
```

## Run Locally

### 1) CLI Prediction

```bash
python predict.py
```

Use custom input:

```bash
python predict.py --input data/sample_customer.json
```

### 2) Flask API

Start API server:

```bash
python app.py
```

Health check:

```bash
curl http://127.0.0.1:5000/health
```

Prediction request:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d @data/sample_customer.json
```

PowerShell alternative:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/predict" `
  -Method Post `
  -ContentType "application/json" `
  -InFile "data/sample_customer.json"
```

### 3) Streamlit App

```bash
streamlit run streamlit_app.py
```

Open:

- `http://localhost:8501`

## Input Schema (Typical Fields)

The app accepts customer profile fields such as:

- `Customer_Age`, `Gender`, `Dependent_count`
- `Education_Level`, `Marital_Status`, `Income_Category`, `Card_Category`
- `Months_on_book`, `Total_Relationship_Count`, `Months_Inactive_12_mon`, `Contacts_Count_12_mon`
- `Credit_Limit`, `Total_Revolving_Bal`, `Avg_Open_To_Buy`
- `Total_Amt_Chng_Q4_Q1`, `Total_Trans_Amt`, `Total_Trans_Ct`
- Optional: `Total_Ct_Chng_Q4_Q1`, `Avg_Utilization_Ratio`

If some fields are missing, preprocessing in `predict.py` fills defaults where possible.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Ensure `data/model.pkl` is included in the repo.
3. In Streamlit Community Cloud, choose:
   - Repository: your repo
   - Branch: `main`
   - Main file path: `streamlit_app.py`

## Notes

- The Flask server must be running for API calls to `127.0.0.1:5000`.
- Streamlit runs on `localhost:8501` and is separate from Flask.
