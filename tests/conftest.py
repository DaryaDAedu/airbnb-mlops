import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample():
    """Признаки для тестирования."""

    return pd.DataFrame({
        "listing_id": [1, 2, 3, 4, 5, 6],
        "snapshot_date": [
            "2026-03-01", "2026-03-15",
            "2026-06-01", "2026-06-15",
            "2026-09-01", "2026-09-15"
        ],
        "price": [100.0, 150.0, 200.0, 250.0, 300.0, 350.0],
        "bedrooms": [1.0, 2.0, 1.0, 2.0, 3.0, 2.0]
    })


@pytest.fixture
def sample_features():
    """Признаки для тестирования pipeline и preprocessor."""

    return pd.DataFrame({
        "accommodates": [2, 2, 4, 5, 6],
        "beds": [1.0, 1.0, 2.0, 2.0, 3.0],
        "bedrooms": [1.0, 1.0, np.nan, 2.0, 3.0],
        "bathrooms": [0.5, 0.5, 1.0, 1.5, 2.0],
        "latitude": [51.51, 51.59, 51.37, 51.39, 51.51],
        "longitude": [-0.19, -0.06, -0.097, -0.27, 0.01],
        "minimum_nights": [4.0, 2.0, 1.0, 1.0, 3.0],
        "room_type": ["Private room", "Entire home/apt", None,
                      "Private room", "Entire home/apt"]
    })
