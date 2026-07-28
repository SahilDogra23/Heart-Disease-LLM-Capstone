# Orchestrate parsing, edge-case handling, and prediction.

from src.parser import parse_input
from src.predictor import predict
from src.data_preprocessing import load_data, remove_duplicates

# Features a user can reasonably report. If any are missing, we ask.
REQUIRED_FEATURES = ["age", "sex", "cp", "trestbps", "chol", "thalach", "exang", "oldpeak"]
# Clinical-test features. If missing, fill with population defaults and flag it.
OPTIONAL_FEATURES = ["fbs", "restecg", "slope", "ca", "thal"]

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

_defaults = None


def get_default_features():
    # Population defaults from training data: median for numeric, mode for categorical.
    global _defaults
    if _defaults is None:
        df = remove_duplicates(load_data("data/heart.csv"))
        defaults = {}
        for col in NUMERIC:
            defaults[col] = float(df[col].median())
        for col in CATEGORICAL:
            defaults[col] = int(df[col].mode()[0])
        _defaults = defaults
    return _defaults


def decide(features):
    # Given a dict of the 13 features (missing = None), decide what to do.
    present = {k: v for k, v in features.items() if v is not None}

    if not present:
        return {"status": "out_of_scope"}

    missing_required = [k for k in REQUIRED_FEATURES if features.get(k) is None]
    if missing_required:
        return {"status": "incomplete", "missing": missing_required, "provided": present}

    defaults = get_default_features()
    complete = dict(features)
    assumed = []
    for k in OPTIONAL_FEATURES:
        if complete.get(k) is None:
            complete[k] = defaults[k]
            assumed.append(k)

    label, proba = predict(complete)
    return {
        "status": "ok",
        "label": label,
        "probability": proba,
        "assumed": assumed,
        "features": complete,
    }


def analyze(user_text):
    # Parse natural language into features, then decide.
    return decide(parse_input(user_text))