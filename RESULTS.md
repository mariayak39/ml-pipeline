# Пример результата запуска

Команда: `uv run python -m src.main`

```json
{
  "status": "SUCCESS",
  "duration_sec": 0.0123,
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

Также проверка другой модели (демонстрация Strategy):

Команда: `uv run python -m src.main --model rf --seed 123`

```json
{
  "model": "RandomForestClassifier",
  "metric": "accuracy",
  "value": 0.9333
}
```

Тесты: `uv run pytest -v` → `4 passed`.
