import os
import dask.dataframe as dd
import pandas as pd

from dask_ml.model_selection import train_test_split
from dask_ml.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

DATA_PATH = "data/sample_customer_data.csv"
OUTPUT_PATH = "outputs/metrics_summary.csv"

FEATURES = [
    "age",
    "income",
    "website_visits",
    "support_tickets",
    "months_active",
    "previous_purchases",
]
TARGET = "churn"

def load_data(path: str = DATA_PATH) -> dd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python src/generate_sample_data.py` first."
        )

    df = dd.read_csv(path)
    return df

def prepare_features(df: dd.DataFrame):
    df = df.dropna()
    X = df[FEATURES]
    y = df[TARGET]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y

def train_and_evaluate() -> pd.DataFrame:
    df = load_data()
    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, shuffle=True
    )

    X_train_np = X_train.compute()
    X_test_np = X_test.compute()
    y_train_np = y_train.compute()
    y_test_np = y_test.compute()

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_np, y_train_np)

    predictions = model.predict(X_test_np)

    metrics = {
        "accuracy": accuracy_score(y_test_np, predictions),
        "precision": precision_score(y_test_np, predictions, zero_division=0),
        "recall": recall_score(y_test_np, predictions, zero_division=0),
        "f1_score": f1_score(y_test_np, predictions, zero_division=0),
    }

    metrics_df = pd.DataFrame([metrics])
    return metrics_df

def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    metrics_df = train_and_evaluate()
    metrics_df.to_csv(OUTPUT_PATH, index=False)

    print("Dask ML workflow complete.")
    print(metrics_df)
    print(f"Saved metrics to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
