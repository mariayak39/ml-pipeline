import numpy as np


class DataValidationError(ValueError):
    pass


def validate_dataset(X: np.ndarray, y: np.ndarray) -> None:
    if X is None or y is None:
        raise DataValidationError("Признаки X или целевая переменная y равны None.")
    if len(X) == 0 or len(y) == 0:
        raise DataValidationError("Датасет пуст.")
    if len(X) != len(y):
        raise DataValidationError(f"Несовпадение размеров: X={len(X)}, y={len(y)}.")
    if np.isnan(X).any() or np.isinf(X).any():
        raise DataValidationError("В матрице признаков обнаружены NaN или Inf значения.")
    if len(np.unique(y)) < 2:
        raise DataValidationError("Для классификации требуется минимум 2 класса.")