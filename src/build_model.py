"""Fit the model on the full dataset and save it for the interface to load."""

import os
import joblib
from sklearn.pipeline import Pipeline

from src.train import load_config, build_model
from src.data_preprocessing import (
    load_data, validate_columns, handle_missing_values,
    remove_duplicates, split_features_target, build_preprocessor,
)


def main(config_path="configs/config.yaml"):
    config = load_config(config_path)

    df = load_data(config["data"]["raw_path"])
    features = config["features"]["numeric"] + config["features"]["categorical"]
    validate_columns(df, features + [config["data"]["target_column"]])
    df = remove_duplicates(df)
    df = handle_missing_values(df)

    X, y = split_features_target(df, config["data"]["target_column"])

    preprocessor = build_preprocessor(
        config["features"]["numeric"], config["features"]["categorical"]
    )
    model = build_model(config["model"])
    pipeline = Pipeline([("preprocess", preprocessor), ("model", model)])
    pipeline.fit(X, y)  # fit on ALL data for the production artifact

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/model.pkl")
    print("Saved trained model to models/model.pkl")


if __name__ == "__main__":
    main()