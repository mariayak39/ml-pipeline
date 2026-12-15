from typing import Any, Callable, Protocol
import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class ModelStrategy(Protocol):
    @property
    def name(self) -> str: ...
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None: ...
    def predict(self, X_test: np.ndarray) -> np.ndarray: ...


class SklearnModelStrategy:
    def __init__(self, model: ClassifierMixin, model_name: str) -> None:
        self._model = model
        self._name = model_name

    @property
    def name(self) -> str:
        return self._name

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self._model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self._model.predict(X_test)


class ModelFactory:
    _REGISTRY: dict[str, tuple[str, Callable[..., ClassifierMixin], dict[str, Any]]] = {
        "logreg": ("LogisticRegression", LogisticRegression, {"max_iter": 500}),
        "rf": ("RandomForestClassifier", RandomForestClassifier, {"n_estimators": 50}),
    }

    @classmethod
    def create(cls, model_name: str, random_state: int, params: dict[str, Any] | None = None) -> ModelStrategy:
        if model_name not in cls._REGISTRY:
            raise ValueError(f"Неизвестная модель: '{model_name}'. Доступны: {list(cls._REGISTRY)}.")

        display_name, model_cls, default_params = cls._REGISTRY[model_name]
        merged_params = {**default_params, "random_state": random_state, **(params or {})}
        return SklearnModelStrategy(model_cls(**merged_params), display_name)