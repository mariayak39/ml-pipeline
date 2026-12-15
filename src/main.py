import argparse
import json
from src.config import ExperimentConfig
from src.pipeline import IrisClassificationPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Воспроизводимый ML-пайплайн классификации")
    parser.add_argument("--model", type=str, default="logreg", choices=["logreg", "rf"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--output", type=str, default="output/report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        model_name=args.model,
        random_state=args.seed,
        test_size=args.test_size,
        output_path=args.output,
    )
    pipeline = IrisClassificationPipeline(config)
    report = pipeline.run()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()