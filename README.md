# ML Pipeline: Iris

## Что это
Учебный пайплайн: данные -> проверка -> split -> preprocess -> train -> eval -> save.
Датасет — Iris из scikit-learn, работает на CPU, без внешних сервисов.

## Как запустить
uv sync --extra test
uv run python -m src.main
uv run pytest -v