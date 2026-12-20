import pandas as pd
import numpy as np
from train import split_data, create_preprocessor


def test_split_data(sample):
    """Проверка корректности разделения данных.
    Что месяцы распределены правильно, а удаляемые колонки не попадают 
    в признаки модели.
    """
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(sample)

    assert len(X_train) == 2
    assert len(X_val) == 2
    assert len(X_test) == 2
    assert y_train.tolist() == [100, 150]
    assert y_val.tolist() == [200, 250]
    assert y_test.tolist() == [300, 350]
    assert list(X_train.columns) == ["bedrooms"]


def test_split_data_unchanged(sample):
    """Проверка, что разделение данных не изменяет переданных данных.
    Сравнивает значения, индексы, столбцы и типы данных.
    """
    original_df = sample.copy(deep=True)
    split_data(sample)
    pd.testing.assert_frame_equal(sample, original_df)


def test_features_from_csv(sample, tmp_path):
    """Проверяет сохранение и чтение CSV."""

    path = tmp_path / "listings.csv"
    sample.to_csv(path, index=False)
    loaded = pd.read_csv(path)

    assert path.is_file()
    pd.testing.assert_frame_equal(loaded, sample)


def test_preprocessor_missing(sample_features):
    """Проверяет обработку пропусков в признаках."""
    preprocessor = create_preprocessor(sample_features)
    result = preprocessor.fit_transform(sample_features)

    assert result.shape[0] == len(sample_features)
    assert not np.isnan(result).any()
    assert result[2, 2] == 1.0
