# Результаты запусков

## 1. Модель по умолчанию

```bash
uv run python -m src.main
```

```json
{
  "status": "SUCCESS",
  "duration_sec": 0.0499,
  "config": {
    "dataset_name": "iris",
    "test_size": 0.2,
    "random_state": 42,
    "model_name": "logreg",
    "model_params": null,
    "output_path": "output/report.json"
  },
  "model": "LogisticRegression",
  "metric": "accuracy",
  "value": 0.9333
}
```

## 2. Смена модели (демонстрация Strategy)

```bash
uv run python -m src.main --model rf --seed 123
```

```json
{
  "status": "SUCCESS",
  "duration_sec": 0.0933,
  "config": {
    "dataset_name": "iris",
    "test_size": 0.2,
    "random_state": 123,
    "model_name": "rf",
    "model_params": null,
    "output_path": "output/report.json"
  },
  "model": "RandomForestClassifier",
  "metric": "accuracy",
  "value": 0.9333
}
```

## 3. Тесты

```bash
uv run pytest -v
```

Результат: `4 passed`.
