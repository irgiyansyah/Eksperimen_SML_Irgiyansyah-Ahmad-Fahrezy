import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def preprocess_data(input_path, output_path):
    # Load dataset
    df = pd.read_excel(input_path)

    # Data cleaning
    df = df.drop_duplicates()
    df = df.dropna()

    # Feature engineering
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])

    # Convert transaction_time to hour
    df["hour"] = pd.to_datetime(
        df["transaction_time"].astype(str),
        format="%H:%M:%S",
        errors="coerce"
    ).dt.hour

    df["day"] = df["transaction_date"].dt.day
    df["month"] = df["transaction_date"].dt.month
    df["day_of_week"] = df["transaction_date"].dt.dayofweek

    # Revenue feature
    df["revenue"] = df["transaction_qty"] * df["unit_price"]

    # Drop rows that become missing after time conversion
    df = df.dropna()

    # Feature selection
    selected_columns = [
        "transaction_qty",
        "unit_price",
        "store_location",
        "hour",
        "day",
        "month",
        "day_of_week",
        "revenue",
        "product_category"
    ]

    df_model = df[selected_columns].copy()

    # Encoding categorical columns
    location_encoder = LabelEncoder()
    target_encoder = LabelEncoder()

    df_model["store_location"] = location_encoder.fit_transform(df_model["store_location"])
    df_model["target"] = target_encoder.fit_transform(df_model["product_category"])

    # Drop original target column
    df_model = df_model.drop(columns=["product_category"])

    # Ensure all columns are numeric
    df_model = df_model.astype({
        "transaction_qty": "float64",
        "unit_price": "float64",
        "store_location": "float64",
        "hour": "float64",
        "day": "float64",
        "month": "float64",
        "day_of_week": "float64",
        "revenue": "float64",
        "target": "int64"
    })

    # Save output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_model.to_csv(output_path, index=False)

    return df_model


if __name__ == "__main__":
    input_path = "../coffee_raw/Coffee Shop Sales.xlsx"
    output_path = "coffee_preprocessing/coffee_preprocessed.csv"

    data = preprocess_data(input_path, output_path)

    print("Preprocessing selesai.")
    print("Shape data:", data.shape)
    print("Kolom dataset:", list(data.columns))
    print("File disimpan ke:", output_path)