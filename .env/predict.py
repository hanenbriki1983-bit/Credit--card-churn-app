from pathlib import Path

import joblib
import pandas as pd


def load_model_artifacts() -> dict:
    model_path = Path(__file__).resolve().parents[1] / "data" / "model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at: {model_path}. Run train.py first."
        )
    return joblib.load(model_path)


def prepare_single_input(raw_input: dict, training_columns: list[str]) -> pd.DataFrame:
    input_df = pd.DataFrame([raw_input])
    input_encoded = pd.get_dummies(input_df, drop_first=True)
    input_aligned = input_encoded.reindex(columns=training_columns, fill_value=0)
    return input_aligned


def predict_customer(raw_input: dict) -> tuple[str, float]:
    artifacts = load_model_artifacts()
    model = artifacts["model"]
    training_columns = artifacts["columns"]

    x_new = prepare_single_input(raw_input, training_columns)
    pred_class = int(model.predict(x_new)[0])
    pred_proba = float(model.predict_proba(x_new)[0, 1])

    label = "Attrited Customer" if pred_class == 1 else "Existing Customer"
    return label, pred_proba


if __name__ == "__main__":
    sample_customer = {
        "Customer_Age": 45,
        "Gender": "F",
        "Dependent_count": 3,
        "Education_Level": "Graduate",
        "Marital_Status": "Married",
        "Income_Category": "$40K - $60K",
        "Card_Category": "Blue",
        "Months_on_book": 39,
        "Total_Relationship_Count": 5,
        "Months_Inactive_12_mon": 1,
        "Contacts_Count_12_mon": 3,
        "Credit_Limit": 12691.0,
        "Total_Revolving_Bal": 777,
        "Avg_Open_To_Buy": 11914.0,
        "Total_Amt_Chng_Q4_Q1": 1.335,
        "Total_Trans_Amt": 1144,
        "Total_Trans_Ct": 42,
    }
    label, probability = predict_customer(sample_customer)
    print(f"Prediction: {label}")
    print(f"Attrition probability: {probability:.4f}")
