# Interface tests: deterministic decision logic plus one real parse call.

from src.interface import decide
from src.parser import parse_input, FEATURE_KEYS


def all_none():
    # A feature dict with every value missing.
    return {k: None for k in FEATURE_KEYS}


def test_out_of_scope_when_no_features():
    result = decide(all_none())
    assert result["status"] == "out_of_scope"


def test_incomplete_when_required_missing():
    features = all_none()
    features["age"] = 50
    features["sex"] = 0
    result = decide(features)
    assert result["status"] == "incomplete"
    assert "cp" in result["missing"]


def test_ok_when_required_present():
    features = all_none()
    provided = {"age": 58, "sex": 1, "cp": 3, "trestbps": 140,
                "chol": 260, "thalach": 140, "exang": 1, "oldpeak": 2.0}
    for k, v in provided.items():
        features[k] = v
    result = decide(features)
    assert result["status"] == "ok"
    assert 0.0 <= result["probability"] <= 1.0
    assert set(result["assumed"]) == {"fbs", "restecg", "slope", "ca", "thal"}


def test_parser_extracts_values_real_call():
    # This test hits the live Groq API.
    result = parse_input("I'm a 55-year-old man with cholesterol of 240.")
    assert set(result.keys()) == set(FEATURE_KEYS)
    assert result["age"] == 55
    assert result["sex"] == 1
    assert result["chol"] == 240
    assert result["trestbps"] is None