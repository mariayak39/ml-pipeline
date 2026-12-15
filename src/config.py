from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class ExperimentConfig:
    dataset_name: str = "iris"
    test_size: float = 0.2
    random_state: int = 42
    model_name: str = "logreg"
    model_params: dict[str, Any] | None = None
    output_path: str = "output/report.json"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)