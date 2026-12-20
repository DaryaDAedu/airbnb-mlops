from unittest.mock import Mock
from fastapi.testclient import TestClient
from api import app


def test_predict():
    """Проверяет POST /predict без настоящей модели."""

    fake_model = Mock()
    fake_model.predict.return_value = [150.0]

    app.state.pipeline = fake_model

    try:
        client = TestClient(app)

        response = client.post("/predict", json={
            "latitude": 55.75,
            "longitude": 37.61,
            "accommodates": 2,
            "bathrooms": 1.0,
            "bedrooms": 1.0,
            "beds": 1.0,
            "minimum_nights": 2.0,
            "neighbourhood_cleansed": "Kingston",
            "property_type": "Entire home",
            "room_type": "Entire home/apt"
        })

        assert response.status_code == 200
        assert response.json() == {"price": 150.0}
        fake_model.predict.assert_called_once()

    finally:
        del app.state.pipeline
