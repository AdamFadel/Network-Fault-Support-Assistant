import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "processed_dataset.csv"
FEATURE_COLS_PATH = PROJECT_ROOT / "data" / "processed" / "feature_columns.json"
MODEL_DIR = PROJECT_ROOT / "ML" / "models"
MODEL_OUTPUT_PATH = MODEL_DIR / "network_fault_model.pkl"


def load_data(data_path: Path, feature_cols_path: Path):
    df = pd.read_csv(data_path)
    with open(feature_cols_path, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)

    X = df[feature_cols].copy()
    y = df["fault_severity"].astype(int)
    return X, y, feature_cols


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "location_encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["location"],
            )
        ],
        remainder="passthrough",
    )


def evaluate_model(name: str, model: Pipeline, X_val: pd.DataFrame, y_val: pd.Series) -> dict:
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    macro_f1 = f1_score(y_val, y_pred, average="macro")
    weighted_f1 = f1_score(y_val, y_pred, average="weighted")

    print(f"\n{'=' * 60}")
    print(f"Model: {name}")
    print(f"Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, digits=4))

    return {
        "name": name,
        "pipeline": model,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


def main():
    X, y, feature_cols = load_data(DATA_PATH, FEATURE_COLS_PATH)

    # Stratified split BEFORE fitting any encoder/model to prevent data leakage
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "DecisionTree_Default": DecisionTreeClassifier(random_state=42),
        "DecisionTree_Balanced": DecisionTreeClassifier(
            max_depth=15, class_weight="balanced", random_state=42
        ),
        "RandomForest_Default": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "RandomForest_Balanced": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    results = []
    for name, classifier in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(name, pipeline, X_val, y_val)
        results.append(metrics)

    # Select best model based on Macro F1 across all 3 severity classes
    best = max(results, key=lambda r: r["macro_f1"])
    print(f"\n>>> Selected Best Model: {best['name']} (Macro F1: {best['macro_f1']:.4f})")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": best["pipeline"],
        "feature_columns": feature_cols,
        "model_name": best["name"],
        "metrics": {
            "accuracy": best["accuracy"],
            "macro_f1": best["macro_f1"],
            "weighted_f1": best["weighted_f1"],
        },
    }
    joblib.dump(artifact, MODEL_OUTPUT_PATH)
    print(f">>> Saved model artifact to: {MODEL_OUTPUT_PATH}")


if __name__ == "__main__":
    main()