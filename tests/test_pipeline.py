import numpy as np
import pytest
from src.config import ExperimentConfig
from src.pipeline import IrisClassificationPipeline
from src.validator import DataValidationError, validate_dataset


def test_validator_rejects_nan():
    X = np.array([[1.0, np.nan], [2.0, 3.0]])
    y = np.array([0, 1])
    with pytest.raises(DataValidationError, match="NaN"):
        validate_dataset(X, y)


def test_validator_rejects_single_class():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([0, 0])
    with pytest.raises(DataValidationError, match="минимум 2 класса"):
        validate_dataset(X, y)


def test_pipeline_reproducibility_and_execution(tmp_path):
    out1 = tmp_path / "rep1.json"
    out2 = tmp_path / "rep2.json"

    cfg1 = ExperimentConfig(model_name="rf", random_state=42, output_path=str(out1))
    cfg2 = ExperimentConfig(model_name="rf", random_state=42, output_path=str(out2))

    res1 = IrisClassificationPipeline(cfg1).run()
    res2 = IrisClassificationPipeline(cfg2).run()

    assert res1["status"] == "SUCCESS"
    assert res1["value"] == res2["value"]
    assert out1.exists()


def test_no_data_leakage_in_preprocessing(tmp_path):
    cfg = ExperimentConfig(model_name="logreg", random_state=42, output_path=str(tmp_path / "r.json"))
    pipeline = IrisClassificationPipeline(cfg)

    X_train = np.array([[0.0, 0.0], [2.0, 2.0]])
    X_test = np.array([[100.0, 100.0]])

    pipeline.preprocess_data(X_train, X_test)
    np.testing.assert_allclose(pipeline.scaler.mean_, [1.0, 1.0])