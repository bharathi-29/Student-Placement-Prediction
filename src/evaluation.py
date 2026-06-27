"""
evaluation.py — Model Evaluation Module
==========================================
Student Placement Predictor | ML Project
Computes classification metrics, generates reports, and selects the best model.

Author: Student Placement Predictor Team
Version: 1.0.0
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from typing import Any

from src.config import BEST_MODEL_METRIC, EVAL_METRICS
from src.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Single Model Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
) -> dict[str, float]:
    """
    Evaluate a trained classification model on the test set.

    Args:
        model: Fitted scikit-learn classifier.
        X_test: Scaled test features.
        y_test: True test labels.
        model_name: Human-readable model name for logging.

    Returns:
        Dictionary of evaluation metrics:
            accuracy, precision, recall, f1, roc_auc.
    """
    y_pred = model.predict(X_test)
    y_proba = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else model.decision_function(X_test)
    )

    metrics = {
        "accuracy":  round(accuracy_score(y_test, y_pred), 6),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 6),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 6),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 6),
        "roc_auc":   round(roc_auc_score(y_test, y_proba), 6),
    }

    logger.info(
        f"  {model_name:<30} | "
        f"Acc={metrics['accuracy']:.4f} | "
        f"P={metrics['precision']:.4f} | "
        f"R={metrics['recall']:.4f} | "
        f"F1={metrics['f1']:.4f} | "
        f"AUC={metrics['roc_auc']:.4f}"
    )
    return metrics


# ---------------------------------------------------------------------------
# Classification Report
# ---------------------------------------------------------------------------

def generate_classification_report(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> str:
    """
    Generate a full scikit-learn classification report string.

    Args:
        model: Fitted scikit-learn classifier.
        X_test: Scaled test features.
        y_test: True test labels.

    Returns:
        Classification report as a formatted string.
    """
    y_pred = model.predict(X_test)
    return classification_report(
        y_test,
        y_pred,
        target_names=["Not Placed", "Placed"],
        digits=4,
    )


# ---------------------------------------------------------------------------
# Confusion Matrix Data
# ---------------------------------------------------------------------------

def get_confusion_matrix(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> np.ndarray:
    """
    Compute the confusion matrix for a trained model.

    Args:
        model: Fitted scikit-learn classifier.
        X_test: Scaled test features.
        y_test: True test labels.

    Returns:
        2×2 NumPy array: [[TN, FP], [FN, TP]].
    """
    y_pred = model.predict(X_test)
    return confusion_matrix(y_test, y_pred)


# ---------------------------------------------------------------------------
# Comparison Table
# ---------------------------------------------------------------------------

def build_comparison_table(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """
    Build a formatted DataFrame comparing all models across all metrics.

    Args:
        results: Dict mapping model_name → metrics dict.

    Returns:
        DataFrame with model names as index and metric columns.
    """
    df = pd.DataFrame(results).T
    df.index.name = "Model"

    # Ensure column order
    ordered_cols = [m for m in EVAL_METRICS if m in df.columns]
    df = df[ordered_cols]

    # Sort by the primary selection metric
    if BEST_MODEL_METRIC in df.columns:
        df = df.sort_values(BEST_MODEL_METRIC, ascending=False)

    logger.info("\n" + "=" * 70)
    logger.info("MODEL COMPARISON TABLE")
    logger.info("=" * 70)
    logger.info("\n" + df.round(4).to_string())
    logger.info("=" * 70)

    return df


# ---------------------------------------------------------------------------
# Best Model Selection
# ---------------------------------------------------------------------------

def select_best_model(
    trained_models: dict[str, Any],
    results: dict[str, dict[str, float]],
    metric: str | None = None,
) -> tuple[str, Any, dict[str, float]]:
    """
    Select the best-performing model based on the specified metric.

    Args:
        trained_models: Dict mapping model_name → fitted classifier.
        results: Dict mapping model_name → metrics dict.
        metric: Metric to use for selection. Defaults to BEST_MODEL_METRIC.

    Returns:
        Tuple of (best_model_name, best_model_object, best_metrics_dict).
    """
    selection_metric = metric or BEST_MODEL_METRIC

    best_name = max(results, key=lambda name: results[name].get(selection_metric, 0))
    best_model = trained_models[best_name]
    best_metrics = results[best_name]

    logger.info(
        f"\n🏆 Best Model: '{best_name}' | "
        f"{selection_metric.upper()} = {best_metrics[selection_metric]:.4f}"
    )
    return best_name, best_model, best_metrics


# ---------------------------------------------------------------------------
# Prediction Probabilities for ROC
# ---------------------------------------------------------------------------

def get_all_roc_scores(
    trained_models: dict[str, Any],
    X_test: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Extract prediction probabilities from all models for ROC curve plotting.

    Args:
        trained_models: Dict mapping model_name → fitted classifier.
        X_test: Scaled test features.

    Returns:
        Dict mapping model_name → predicted probability array (class 1).
    """
    roc_scores: dict[str, np.ndarray] = {}

    for name, model in trained_models.items():
        try:
            if hasattr(model, "predict_proba"):
                roc_scores[name] = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                scores = model.decision_function(X_test)
                # Normalize to [0, 1]
                scores_min, scores_max = scores.min(), scores.max()
                roc_scores[name] = (scores - scores_min) / (scores_max - scores_min + 1e-9)
        except Exception as exc:
            logger.warning(f"Could not extract ROC scores for {name}: {exc}")

    return roc_scores


# ---------------------------------------------------------------------------
# Summary Report
# ---------------------------------------------------------------------------

def print_evaluation_summary(
    best_name: str,
    best_metrics: dict[str, float],
    comparison_df: pd.DataFrame,
) -> None:
    """
    Print a formatted evaluation summary to the console.

    Args:
        best_name: Name of the best model.
        best_metrics: Metrics dict for the best model.
        comparison_df: Full model comparison DataFrame.
    """
    separator = "=" * 70
    logger.info(f"\n{separator}")
    logger.info("EVALUATION SUMMARY")
    logger.info(separator)
    logger.info(f"Best Model         : {best_name}")
    for metric, value in best_metrics.items():
        logger.info(f"  {metric:<18}: {value:.4f}")
    logger.info(separator)
