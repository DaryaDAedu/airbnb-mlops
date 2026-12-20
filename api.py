import os
import pickle

import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = os.getenv("MODEL_PATH", "/models/model.pkl")

with open(MODEL_PATH, "rb") as f:
    pipeline = pickle.load(f)

app = FastAPI(title="Price Prediction")


class Listing(BaseModel):
    latitude: float | None = None
    longitude: float | None = None
    accommodates: int | None = None
    bathrooms: float | None = None
    bedrooms: int | None = None
    beds: int | None = None
    minimum_nights: int | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": pipeline is not None}


@app.post("/predict")
def predict(listing: Listing):
    X = pd.DataFrame([listing.model_dump()])
    X = X.replace({None: float('nan')})
    prediction = pipeline.predict(X)[0]

    return {"price": float(prediction)}
