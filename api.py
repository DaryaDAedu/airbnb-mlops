import os
import pickle

import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel
from contextlib import asynccontextmanager

MODEL_PATH = os.getenv("MODEL_PATH", "/models/model.pkl")


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(MODEL_PATH, "rb") as file:
        app.state.pipeline = pickle.load(file)
    yield

app = FastAPI(title="Price Prediction", lifespan=lifespan)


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
    return {"status": "ok", "model_loaded": hasattr(app.state, "pipeline")}


@app.post("/predict")
def predict(listing: Listing):
    X = pd.DataFrame([listing.model_dump()])
    X = X.replace({None: float('nan')})
    prediction = app.state.pipeline.predict(X)[0]

    return {"price": float(prediction)}
