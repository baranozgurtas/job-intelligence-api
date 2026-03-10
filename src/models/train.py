"""
Training pipeline for job posting classifier.

Trains text classification models (TF-IDF + classifier) to categorize
job postings into ML Engineer, Data Engineer, or Data Scientist roles.
Supports multiple classifier types for experiment comparison via MLflow.
Handles class imbalance with stratified splitting and class weights.
"""

import json
import logging
import os
import sys
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def load_config(config_path: str | None = None) -> dict:
    config_path = config_path or str(PROJECT_ROOT / "configs" / "train_config.yaml")
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_classifier(clf_type: str, params: dict):
    """Instantiate classifier by type."""
    classifiers = {
        "logistic_regression": LogisticRegression,
        "random_forest": RandomForestClassifier,
        "svm": LinearSVC,
        "gradient_boosting": GradientBoostingClassifier,
    }
    if clf_type not in classifiers:
        raise ValueError(f"Unknown classifier: {clf_type}. Choose from {list(classifiers.keys())}")
    return classifiers[clf_type](**params)


def build_pipeline(config: dict, clf_type: str | None = None) -> Pipeline:
    """Build sklearn pipeline: TF-IDF vectorizer + classifier."""
    tf_config = config["text_features"]
    vectorizer = TfidfVectorizer(
        max_features=tf_config["max_features"],
        ngram_range=tuple(tf_config["ngram_range"]),
        min_df=tf_config["min_df"],
        max_df=tf_config["max_df"],
        sublinear_tf=True,
        strip_accents="unicode",
    )
    clf_type = clf_type or config["classifier"]["type"]
    clf_params = config["classifier"].get(clf_type, {})
    classifier = get_classifier(clf_type, clf_params)
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def prepare_data(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed data and split."""
    data_path = PROJECT_ROOT / "data" / "job_postings.csv"
    if not data_path.exists():
        logger.info("Processed dataset not found. Running preprocessing...")
        from src.data.preprocess import load_and_preprocess

        df = load_and_preprocess()
        data_path.parent.mkdir(exist_ok=True)
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)

    # Ensure text column exists
    if "text" not in df.columns:
        if "job_title" in df.columns and "job_skills" in df.columns:
            df["text"] = df["job_title"] + " | " + df["job_skills"]
        elif "title" in df.columns and "description" in df.columns:
            df["text"] = df["title"] + " — " + df["description"]
        else:
            raise ValueError(f"Cannot build text feature. Columns: {list(df.columns)}")

    train_df, test_df = train_test_split(
        df,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify=df["role"],
    )
    logger.info(f"Train: {len(train_df)}, Test: {len(test_df)}")
    logger.info(f"Train distribution:\n{train_df['role'].value_counts().to_string()}")
    return train_df, test_df


def train_single_model(
    config: dict,
    clf_type: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:
    """Train a single model variant and log to MLflow."""
    X_train, y_train = train_df["text"], train_df["role"]
    X_test, y_test = test_df["text"], test_df["role"]

    clf_params = config["classifier"].get(clf_type, {})

    with mlflow.start_run(run_name=f"{clf_type}-v{config['model']['version']}") as run:
        logger.info(f"[{clf_type}] MLflow run ID: {run.info.run_id}")

        # Log params
        mlflow.log_params(
            {
                "classifier_type": clf_type,
                "max_features": config["text_features"]["max_features"],
                "ngram_range": str(config["text_features"]["ngram_range"]),
                "n_train": len(train_df),
                "n_test": len(test_df),
                "class_balance": str(y_train.value_counts().to_dict()),
            }
        )
        mlflow.log_params({f"clf_{k}": v for k, v in clf_params.items()})

        # Build and train
        pipeline = build_pipeline(config, clf_type)
        logger.info(f"[{clf_type}] Training...")
        pipeline.fit(X_train, y_train)

        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config["data"]["random_state"])
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")
        logger.info(f"[{clf_type}] CV F1 (macro): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

        # Evaluate
        y_pred = pipeline.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_macro": f1_score(y_test, y_pred, average="macro"),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            "precision_macro": precision_score(y_test, y_pred, average="macro"),
            "recall_macro": recall_score(y_test, y_pred, average="macro"),
            "cv_f1_mean": cv_scores.mean(),
            "cv_f1_std": cv_scores.std(),
        }
        mlflow.log_metrics(metrics)

        # Per-class metrics
        report = classification_report(y_test, y_pred)
        logger.info(f"[{clf_type}]\n{report}")

        # Save report
        report_path = ARTIFACTS_DIR / f"classification_report_{clf_type}.txt"
        report_path.parent.mkdir(exist_ok=True)
        report_path.write_text(report)
        mlflow.log_artifact(str(report_path))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=sorted(y_train.unique()))
        cm_path = ARTIFACTS_DIR / f"confusion_matrix_{clf_type}.json"
        cm_path.write_text(
            json.dumps(
                {
                    "labels": sorted(y_train.unique().tolist()),
                    "matrix": cm.tolist(),
                },
                indent=2,
            )
        )
        mlflow.log_artifact(str(cm_path))

        # Log model to MLflow
        mlflow.sklearn.log_model(pipeline, artifact_path="model")

        return {
            "run_id": run.info.run_id,
            "clf_type": clf_type,
            "metrics": metrics,
            "pipeline": pipeline,
        }


def train(config_path: str | None = None) -> dict:
    """Full training pipeline: train multiple models, pick best, save."""
    config = load_config(config_path)

    # MLflow setup
    mlflow_config = config["mlflow"]
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", mlflow_config.get("tracking_uri", "mlruns"))

    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.search_experiments()
        logger.info(f"Connected to MLflow at {tracking_uri}")
    except Exception:
        local_uri = str(PROJECT_ROOT / "mlruns")
        mlflow.set_tracking_uri(local_uri)
        logger.info(f"MLflow server not available, using local tracking: {local_uri}")

    mlflow.set_experiment(mlflow_config["experiment_name"])

    # Prepare data (shared across all models)
    train_df, test_df = prepare_data(config)

    # Train multiple classifiers for comparison
    model_types = ["logistic_regression", "random_forest", "gradient_boosting"]
    results = []

    for clf_type in model_types:
        try:
            result = train_single_model(config, clf_type, train_df, test_df)
            results.append(result)
            logger.info(f"[{clf_type}] F1 macro: {result['metrics']['f1_macro']:.4f}")
        except Exception as e:
            logger.error(f"[{clf_type}] Training failed: {e}")

    if not results:
        raise RuntimeError("All model training runs failed")

    # Pick best model by F1 macro
    best = max(results, key=lambda r: r["metrics"]["f1_macro"])
    logger.info(f"\nBest model: {best['clf_type']} (F1 macro: {best['metrics']['f1_macro']:.4f})")

    # Save best model locally for API serving
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    model_path = ARTIFACTS_DIR / "model.joblib"
    joblib.dump(best["pipeline"], model_path)

    labels = sorted(train_df["role"].unique().tolist())
    label_path = ARTIFACTS_DIR / "labels.json"
    with open(label_path, "w") as f:
        json.dump(labels, f)

    # Save experiment summary
    summary = {
        "best_model": best["clf_type"],
        "best_f1_macro": best["metrics"]["f1_macro"],
        "all_results": [
            {"model": r["clf_type"], "f1_macro": r["metrics"]["f1_macro"], "accuracy": r["metrics"]["accuracy"]}
            for r in results
        ],
    }
    summary_path = ARTIFACTS_DIR / "experiment_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Best model saved to {model_path}")
    return {"best": best["clf_type"], "metrics": best["metrics"], "all_results": summary["all_results"]}


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    results = train(config_path)
    print(f"\n{'=' * 60}")
    print("Training complete.")
    print(f"Best model: {results['best']}")
    print(f"{'=' * 60}")
    print("\nAll models:")
    for r in results["all_results"]:
        print(f"  {r['model']:25s}  F1={r['f1_macro']:.4f}  Acc={r['accuracy']:.4f}")
