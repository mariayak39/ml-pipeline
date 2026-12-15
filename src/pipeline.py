from abc import ABC, abstractmethod
import json
from pathlib import Path
import time
from typing import Any
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import ExperimentConfig
from src.strategies import ModelFactory, ModelStrategy
from src.validator import validate_dataset


class BaseClassificationPipeline(ABC):
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.scaler = StandardScaler()
        self.model: ModelStrategy = ModelFactory.create(
            config.model_name, config.random_state, config.model_params
        )

    def run(self) -> dict[str, Any]:
        start_time = time.perf_counter()
        X, y = self.load_data()
        self.validate_data(X, y)
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        X_train_proc, X_test_proc = self.preprocess_data(X_train, X_test)
        self.train_model(X_train_proc, y_train)
        metric_name, metric_value = self.evaluate_model(X_test_proc, y_test)
        duration = round(time.perf_counter() - start_time, 4)
        report = self.build_report(metric_name, metric_value, duration)
        self.save_result(report)
        return report

    @abstractmethod
    def load_data(self) -> tuple[np.ndarray, np.ndarray]:
        pass

    def validate_data(self, X: np.ndarray, y: np.ndarray) -> None:
        validate_dataset(X, y)

    def split_data(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y,
        )

    def preprocess_data(
        self, X_train: np.ndarray, X_test: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        return X_train_scaled, X_test_scaled

    def train_model(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)

    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray) -> tuple[str, float]:
        preds = self.model.predict(X_test)
        score = float(accuracy_score(y_test, preds))
        return "accuracy", round(score, 4)

    def build_report(self, metric_name: str, metric_value: float, duration: float) -> dict[str, Any]:
        return {
            "status": "SUCCESS",
            "duration_sec": duration,
            "config": self.config.to_dict(),
            "model": self.model.name,
            "metric": metric_name,
            "value": metric_value,
        }

    def save_result(self, report: dict[str, Any]) -> None:
        out_path = Path(self.config.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


class IrisClassificationPipeline(BaseClassificationPipeline):
    def load_data(self) -> tuple[np.ndarray, np.ndarray]:
        data = load_iris()
        return data.data, data.target