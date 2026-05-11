import os
import numpy as np
import pandas as pd

OUTPUT_PATH = "data/sample_customer_data.csv"

def generate_sample_data(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 70, n_rows)
    income = rng.normal(65000, 18000, n_rows).clip(20000, 150000)
    website_visits = rng.poisson(6, n_rows)
    support_tickets = rng.poisson(1.2, n_rows)
    months_active = rng.integers(1, 60, n_rows)
    previous_purchases = rng.poisson(3, n_rows)

    churn_score = (
        0.03 * (age < 25)
        + 0.000012 * (70000 - income)
        + 0.10 * support_tickets
        - 0.04 * website_visits
        - 0.03 * previous_purchases
        - 0.015 * months_active
        + rng.normal(0, 0.7, n_rows)
    )

    churn_probability = 1 / (1 + np.exp(-churn_score))
    churn = (churn_probability > np.quantile(churn_probability, 0.62)).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "income": income.round(2),
            "website_visits": website_visits,
            "support_tickets": support_tickets,
            "months_active": months_active,
            "previous_purchases": previous_purchases,
            "churn": churn,
        }
    )

    return df

def main() -> None:
    os.makedirs("data", exist_ok=True)
    df = generate_sample_data()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated sample data at {OUTPUT_PATH}")
    print(df.head())

if __name__ == "__main__":
    main()
