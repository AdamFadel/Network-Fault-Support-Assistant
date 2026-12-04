from pathlib import Path
from typing import Any, Dict, Union
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "ML" / "models" / "network_fault_model.pkl"

SEVERITY_LABELS = {
    0: "No fault / Normal (0)",
    1: "Moderate disruption (1)",
    2: "Severe network fault (2)",
}

_MODEL_CACHE: Dict[str, Any] = {}


def _load_artifact(model_path: Path = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    path_str = str(model_path)
    if path_str not in _MODEL_CACHE:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Run `python ML/train_model.py` first."
            )
        _MODEL_CACHE[path_str] = joblib.load(model_path)
    return _MODEL_CACHE[path_str]


def predict_fault(
    features: Dict[str, Any], model_path: Union[str, Path] = DEFAULT_MODEL_PATH
) -> Dict[str, Any]:
    """
    Predict network fault severity (0, 1, or 2) from a dictionary of feature values.

    Any omitted count/volume features default to 0.
    Omitted 'location' defaults to 'unknown' (handled gracefully by OneHotEncoder).
    """
    if not isinstance(features, dict):
        raise ValueError("`features` must be a dictionary mapping feature names to values.")

    artifact = _load_artifact(Path(model_path))
    pipeline = artifact["pipeline"]
    feature_cols = artifact["feature_columns"]

    row: Dict[str, Any] = {}
    for col in feature_cols:
        if col == "location":
            val = features.get("location", "unknown")
            row[col] = "unknown" if val is None else str(val)
        else:
            val = features.get(col, 0)
            row[col] = 0 if val is None else float(val)

    input_df = pd.DataFrame([row], columns=feature_cols)

    pred_class = int(pipeline.predict(input_df)[0])
    proba = pipeline.predict_proba(input_df)[0]
    classes = [int(c) for c in pipeline.classes_]

    probabilities = {
        str(cls): round(float(prob), 4) for cls, prob in zip(classes, proba)
    }

    return {
        "predicted_severity": pred_class,
        "severity_description": SEVERITY_LABELS.get(pred_class, "Unknown"),
        "probabilities": probabilities,
        "model_used": artifact.get("model_name", "RandomForest"),
    }


if __name__ == "__main__":
    sample_input = {
        "location": "location 118",
        "event__event_type_11__count": 2,
        "log__feature_82__count": 1,
        "log__volume_sum": 5,
        "severity_type__severity_type_1__count": 1,
    }
    print(predict_fault(sample_input))