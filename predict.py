import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("data/model.pkl")
DATASET_PATH = Path("data/credit-card-customers/BankChurners.csv")

CATEGORICAL_FIELDS = [
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
]

NUMERIC_FIELDS = [
    "Customer_Age",
    "Dependent_count",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
]


def load_defaults() -> dict:
    if not DATASET_PATH.exists():
        return {}
    df = pd.read_csv(DATASET_PATH)
    numeric_defaults = df[NUMERIC_FIELDS].median(numeric_only=True).to_dict()
    return {k: float(v) for k, v in numeric_defaults.items()}


def prepare_input(raw: dict, expected_columns: list[str], numeric_defaults: dict) -> pd.DataFrame:
    record = raw.copy()

    # Sensible derivation when utilization ratio is missing.
    if "Avg_Utilization_Ratio" not in record:
        credit_limit = float(record.get("Credit_Limit", 0) or 0)
        revolving = float(record.get("Total_Revolving_Bal", 0) or 0)
        record["Avg_Utilization_Ratio"] = (revolving / credit_limit) if credit_limit else numeric_defaults.get(
            "Avg_Utilization_Ratio", 0.0
        )

    # Fill any still-missing numeric features with training medians.
    for field in NUMERIC_FIELDS:
        if field not in record or record[field] in ("", None):
            record[field] = numeric_defaults.get(field, 0.0)

    for field in CATEGORICAL_FIELDS:
        if field not in record or record[field] in ("", None):
            record[field] = "Unknown"

    base_df = pd.DataFrame([record])
    encoded_df = pd.get_dummies(base_df, columns=CATEGORICAL_FIELDS, drop_first=True)
    encoded_df = encoded_df.reindex(columns=expected_columns, fill_value=0)
    return encoded_df


def predict_customer(raw_customer: dict) -> dict:
    model_bundle = joblib.load(MODEL_PATH)
    model = model_bundle["model"]
    expected_columns = model_bundle["columns"]
    defaults = load_defaults()

    features = prepare_input(raw_customer, expected_columns, defaults)
    pred = int(model.predict(features)[0])
    prob_existing = float(model.predict_proba(features)[0][1]) if hasattr(model, "predict_proba") else None
    label = "Existing Customer" if pred == 1 else "Attrited Customer"

    result = {
        "prediction_class": pred,
        "prediction_label": label,
        "model_name": model_bundle.get("model_name", "unknown"),
    }
    if prob_existing is not None:
        result["probability_existing_customer"] = prob_existing
        result["probability_attrited_customer"] = 1.0 - prob_existing
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict credit-card churn from a JSON customer profile.")
    parser.add_argument(
        "--input",
        default="data/sample_customer.json",
        help="Path to input JSON file (default: data/sample_customer.json)",
    )
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        raw_customer = json.load(f)

    result = predict_customer(raw_customer)
    print(f"Prediction: {result['prediction_label']} (class={result['prediction_class']})")
    if "probability_existing_customer" in result:
        print(f"Probability of Existing Customer (class=1): {result['probability_existing_customer']:.4f}")


if __name__ == "__main__":
    main()
