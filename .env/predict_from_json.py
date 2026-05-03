import json
import sys
from pathlib import Path

from predict import predict_customer


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python .\\.env\\predict_from_json.py <path_to_customer.json>")
        sys.exit(1)

    json_path = Path(sys.argv[1]).resolve()
    if not json_path.exists():
        print(f"File not found: {json_path}")
        sys.exit(1)

    with json_path.open("r", encoding="utf-8") as f:
        customer_data = json.load(f)

    label, probability = predict_customer(customer_data)
    print(f"Prediction: {label}")
    print(f"Attrition probability: {probability:.4f}")


if __name__ == "__main__":
    main()
