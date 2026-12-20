import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)


MODEL_PATH = Path(os.getenv("MODEL_PATH", "model.pkl"))


def split_data(df):
    df = df.copy()
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])

    train = df[df["snapshot_date"].dt.month == 3].copy()
    val = df[df["snapshot_date"].dt.month == 6].copy()
    test = df[df["snapshot_date"].dt.month == 9].copy()

    drop_cols = ["price", "listing_id", "snapshot_date"]

    X_train = train.drop(columns=drop_cols)
    y_train = train["price"]

    X_val = val.drop(columns=drop_cols)
    y_val = val["price"]

    X_test = test.drop(columns=drop_cols)
    y_test = test["price"]

    return X_train, y_train, X_val, y_val, X_test, y_test


def create_preprocessor(df):
    mode_cols = ["accommodates", "beds", "bedrooms", "bathrooms"]
    median_cols = ["latitude", "longitude", "minimum_nights"]

    cat_cols = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("mode", SimpleImputer(strategy="most_frequent"), mode_cols),
            ("median", SimpleImputer(strategy="median"), median_cols),
            ("cat", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ), cat_cols)
        ]
    )

    return preprocessor


def create_pipeline(df, n_estimators=10):
    preprocessor = create_preprocessor(df)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                n_estimators=n_estimators,
                random_state=42,
                n_jobs=-1
            ),
            func=np.log1p,
            inverse_func=np.expm1
        ))
    ])


def main():
    S3_BUCKET = os.environ["S3_BUCKET"]
    S3_KEY = os.environ["S3_KEY"]
    S3_ENDPOINT_URL = os.environ["S3_ENDPOINT_URL"]
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL,
        region_name="ru-central1"
    )
    response = s3.get_object(Bucket=S3_BUCKET, Key=S3_KEY)
    df = pd.read_csv(response["Body"])
    print("Размер данных:", df.shape)

    X_train, y_train, X_val, y_val, X_test, y_test = split_data(df)
    pipeline = create_pipeline(X_train, n_estimators=100)
    pipeline.fit(X_train, y_train)

    def get_metrics(y_true, y_pred):
        return {
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R2": r2_score(y_true, y_pred),
            "MAPE (%)": mean_absolute_percentage_error(y_true, y_pred) * 100
        }

    scores = pd.DataFrame({
        "Validation": get_metrics(y_val, pipeline.predict(X_val)),
        "Test": get_metrics(y_test, pipeline.predict(X_test))
    }).T
    print(scores.round(3))

    # Сохранение модели
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Модель сохранена: {MODEL_PATH}")


if __name__ == "__main__":
    main()
