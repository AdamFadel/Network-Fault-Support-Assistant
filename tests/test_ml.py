import sys
from pathlib import Path
import pytest

# Ensure repository root is on sys.path for both pytest and VS Code Pylance
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ML.ml_predictor import predict_fault


def test_predict_fault_valid_input():
    sample_features = {
        "location": "location 118",
        "event__event_type_11__count": 2,
        "log__feature_82__count": 1,
        "log__volume_sum": 5,
        "severity_type__severity_type_1__count": 1,
    }
    result = predict_fault(sample_features)

    assert isinstance(result, dict)
    assert result["predicted_severity"] in {0, 1, 2}
    assert set(result["probabilities"].keys()) == {"0", "1", "2"}
    assert pytest.approx(sum(result["probabilities"].values()), abs=1e-3) == 1.0


def test_predict_fault_unseen_location_and_empty_counts():
    result = predict_fault({"location": "location 999999"})

    assert result["predicted_severity"] in {0, 1, 2}
    assert pytest.approx(sum(result["probabilities"].values()), abs=1e-3) == 1.0


def test_predict_fault_missing_location():
    result = predict_fault({"event__event_type_15__count": 3})
    assert result["predicted_severity"] in {0, 1, 2}


def test_predict_fault_invalid_type_raises():
    with pytest.raises(ValueError):
        predict_fault("not_a_dict")  # type: ignore[arg-type]