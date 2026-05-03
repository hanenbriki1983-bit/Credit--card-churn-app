from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    cols_to_drop = [
        "CLIENTNUM",
        "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1",
        "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2",
    ]
    existing_cols_to_drop = [c for c in cols_to_drop if c in df.columns]
    cleaned_df = df.drop(columns=existing_cols_to_drop).copy()

    target_map = {"Existing Customer": 0, "Attrited Customer": 1}
    y = cleaned_df["Attrition_Flag"].map(target_map)
    if y.isnull().any():
        raise ValueError("Unexpected value found in Attrition_Flag column.")

    X_raw = cleaned_df.drop(columns=["Attrition_Flag"])
    X = pd.get_dummies(X_raw, drop_first=True)
    return X, y


def train_and_save_model() -> Path:
    root_dir = Path(__file__).resolve().parents[1]
    csv_path = root_dir / "data" / "credit-card-customers" / "BankChurners.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    X, y = prepare_features_and_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=1
        ),
    }

    results: dict[str, dict[str, float]] = {}
    fitted_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        results[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }

        print(f"\n{name} Metrics:")
        print(f"Accuracy:  {results[name]['accuracy']:.4f}")
        print(f"Precision: {results[name]['precision']:.4f}")
        print(f"Recall:    {results[name]['recall']:.4f}")
        print(f"F1 Score:  {results[name]['f1']:.4f}")
        print(f"ROC-AUC:   {results[name]['roc_auc']:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print("Classification Report:")
        print(classification_report(y_test, y_pred, digits=4))

    best_model_name = max(results, key=lambda name: results[name]["roc_auc"])
    best_model = fitted_models[best_model_name]

    model_artifacts = {
        "model_name": best_model_name,
        "model": best_model,
        "columns": X.columns.tolist(),
    }
    model_path = root_dir / "data" / "model.pkl"
    joblib.dump(model_artifacts, model_path)
    print(f"\nSaved best model ({best_model_name}) to: {model_path}")
    return model_path


if __name__ == "__main__":
    train_and_save_model()
