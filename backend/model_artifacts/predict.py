from pathlib import Path
from typing import Any, Dict, Mapping, Optional
import pickle
import pandas as pd

# Centralize model loading and inference utilities.
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
MODEL_VERSION = "1.0.0"


def load_model(model_path: Path = MODEL_PATH):
    """Load and return the trained model from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}")

    with open(model_path, "rb") as f:
        return pickle.load(f)


def _prepare_features(payload: Mapping[str, Any]) -> pd.DataFrame:
    """Build the model-ready dataframe from incoming payload."""
    feature_order = [
        "bmi",
        "age_group",
        "lifestyle_risk",
        "city_tier",
        "income_lpa",
        "occupation",
    ]

    try:
        row = {feature: payload[feature] for feature in feature_order}
    except KeyError as exc:  # surface missing fields clearly
        raise ValueError(f"Missing feature in payload: {exc.args[0]}") from exc

    return pd.DataFrame([row])


def run_inference(model, payload: Mapping[str, Any]) -> Dict[str, Optional[Any]]:
    """Run prediction and return structured response pieces."""
    input_df = _prepare_features(payload)
    pred_class = model.predict(input_df)[0]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0]
        classes = getattr(model, "classes_", [])
        class_probabilities = {str(cls): float(round(p, 4)) for cls, p in zip(classes, proba)}
        confidence = float(round(max(proba), 4))
    else:
        class_probabilities = None
        confidence = None

    return {
        "predicted_category": str(pred_class),
        "confidence": confidence,
        "class_probabilities": class_probabilities,
    }
