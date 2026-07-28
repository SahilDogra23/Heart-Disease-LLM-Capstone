"""Load the trained model and run predictions on a feature dictionary."""

import joblib
import pandas as pd

MODEL_PATH = "models/model.pkl"

FEATURE_KEYS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

_model = None


def load_model():
    """Load the model once and reuse it (avoids reloading on every call)."""
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict(features):
    """Given a complete dict of the 13 features, return (label, probability).

    label: 1 = heart disease predicted, 0 = not.
    probability: model's probability of heart disease.
    """
    model = load_model()
    row = pd.DataFrame([[features[k] for k in FEATURE_KEYS]], columns=FEATURE_KEYS)
    label = int(model.predict(row)[0])
    proba = float(model.predict_proba(row)[0][1])
    return label, proba


if __name__ == "__main__":
    example = {
        "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
        "fbs": 1, "restecg": 0, "thalach": 150, "exang": 0, "oldpeak": 2.3,
        "slope": 0, "ca": 0, "thal": 1,
    }
    label, proba = predict(example)
    print(f"Prediction: {label}  (1 = disease, 0 = no disease)")
    print(f"Probability of heart disease: {proba:.1%}")