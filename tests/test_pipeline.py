import pickle
import pandas as pd
import numpy as np
from train import create_pipeline


def test_pipeline_predictions(sample_features):
    """Проверяет, что pipeline возвращает предсказание для каждой строки."""
    y = pd.Series([100.0, 150.0, 200.0, 250.0, 300.0])

    pipeline = create_pipeline(sample_features, n_estimators=10)
    pipeline.fit(sample_features, y)
    predictions = pipeline.predict(sample_features)

    assert len(predictions) == len(sample_features)


def test_pipeline_predictions(sample_features):
    """Проверяет количество предсказаний pipeline."""
    y = pd.Series([100.0, 150.0, 200.0, 250.0, 300.0])

    pipeline = create_pipeline(sample_features, n_estimators=10)
    pipeline.fit(sample_features, y)
    predictions = pipeline.predict(sample_features)

    assert len(predictions) == len(sample_features)


def test_pipeline_pickle(sample_features, tmp_path):
    """Проверяет совпадение предсказаний до и после загрузки модели."""

    y = pd.Series([100.0, 150.0, 200.0, 250.0, 300.0])

    pipeline = create_pipeline(sample_features, n_estimators=10)
    pipeline.fit(sample_features, y)
    predictions_before = pipeline.predict(sample_features)
    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)

    with open(model_path, "rb") as file:
        loaded_pipeline = pickle.load(file)

    predictions_after = loaded_pipeline.predict(sample_features)

    np.testing.assert_allclose(predictions_before, predictions_after)
