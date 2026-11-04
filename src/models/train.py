from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.features.build_features import build_preprocessor
from src.models.evaluate import evaluate_model
from src.utils.logger import get_logger


logger = get_logger(__name__)


def load_config():

    with open("params.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def train_models():

    config = load_config()

    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    X_train = train_df.drop(columns=["Churn"])
    y_train = train_df["Churn"]

    X_test = test_df.drop(columns=["Churn"])
    y_test = test_df["Churn"]

    random_state = config["model"]["random_state"]

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=config["model"]["max_iter"],
            class_weight="balanced",
            random_state=random_state
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=random_state
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=config["model"]["n_estimators"],
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1
        )
    }

    mlflow.set_tracking_uri(
        config["mlflow"]["tracking_uri"]
    )

    mlflow.set_experiment(
        config["mlflow"]["experiment_name"]
    )

    best_f1 = -1
    best_model = None
    best_model_name = None
    best_metrics = None

    for model_name, classifier in models.items():

        logger.info("Training %s", model_name)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier)
            ]
        )

        with mlflow.start_run(run_name=model_name):

            pipeline.fit(X_train, y_train)

            metrics = evaluate_model(
                pipeline,
                X_test,
                y_test
            )

            mlflow.log_param("algorithm", model_name)

            mlflow.log_metrics(metrics)

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                skops_trusted_types=["numpy.dtype","sklearn.tree._tree.Tree"]
            )

            print(f"\n{model_name} metrics:")
            print(metrics)

            if metrics["f1_score"] > best_f1:

                best_f1 = metrics["f1_score"]
                best_model = pipeline
                best_model_name = model_name
                best_metrics = metrics

    if best_model is None:
        raise RuntimeError("No model was successfully trained")

    # Save the best model
    model_directory = Path("artifacts/model")
    model_directory.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        best_model,
        model_directory / "model.joblib"
    )

    # Save evaluation metrics
    reports_directory = Path("reports")
    reports_directory.mkdir(parents=True, exist_ok=True)

    pd.Series(best_metrics).to_json(
        reports_directory / "metrics.json",
        indent=4
    )

    logger.info("Best model: %s", best_model_name)
    logger.info("Best F1-score: %.4f", best_f1)
    logger.info("Best model saved successfully")


if __name__ == "__main__":
    train_models()