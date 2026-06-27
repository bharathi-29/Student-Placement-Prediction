"""
train.py — Model Training Script
===================================
Student Placement Predictor | ML Project
Trains, evaluates, and persists all classification models.

Run:
    python src/train.py

Author: Student Placement Predictor Team
Version: 1.0.0
"""

import sys
import joblib
from pathlib import Path

# Ensure project root is on sys.path when running as a script
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src.config import (
    MODEL_PATH,
    MODEL_DIR,
    PARAM_GRIDS,
    RANDOMIZED_SEARCH_MODELS,
    RANDOMIZED_SEARCH_ITER,
    CV_FOLDS,
    SCORING_METRIC,
    RANDOM_STATE,
    BEST_MODEL_METRIC,
)
from src.preprocess import run_preprocessing_pipeline
from src.evaluation import (
    evaluate_model,
    build_comparison_table,
    select_best_model,
    get_all_roc_scores,
    print_evaluation_summary,
)
from src.utils import get_logger, ensure_dir, timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------

def get_model_registry() -> dict:
    """
    Return a dict mapping model names to (unfitted) scikit-learn estimator instances.

    Returns:
        Dictionary of model_name → estimator.
    """
    return {
        "Logistic Regression": LogisticRegression(
            random_state=RANDOM_STATE, max_iter=500
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_jobs=-1
        ),
        "Support Vector Machine": SVC(
            random_state=RANDOM_STATE, probability=True
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
        "Extra Trees": ExtraTreesClassifier(
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "AdaBoost": AdaBoostClassifier(
            random_state=RANDOM_STATE,
        ),
    }


# ---------------------------------------------------------------------------
# Single Model Training
# ---------------------------------------------------------------------------

def train_single_model(
    name: str,
    estimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
):
    """
    Train a single model with hyperparameter tuning via GridSearchCV or RandomizedSearchCV.

    Args:
        name: Model name (used to look up hyperparameter grid).
        estimator: Unfitted scikit-learn estimator.
        X_train: Scaled training features.
        y_train: Training labels.

    Returns:
        Best fitted estimator after hyperparameter search.
    """
    param_grid = PARAM_GRIDS.get(name, {})

    if not param_grid:
        logger.info(f"  Training {name} without hyperparameter search...")
        estimator.fit(X_train, y_train)
        return estimator

    if name in RANDOMIZED_SEARCH_MODELS:
        logger.info(
            f"  Training {name} with RandomizedSearchCV "
            f"(n_iter={RANDOMIZED_SEARCH_ITER}, cv={CV_FOLDS})..."
        )
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_grid,
            n_iter=RANDOMIZED_SEARCH_ITER,
            cv=CV_FOLDS,
            scoring=SCORING_METRIC,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0,
            refit=True,
        )
    else:
        logger.info(
            f"  Training {name} with GridSearchCV (cv={CV_FOLDS})..."
        )
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=CV_FOLDS,
            scoring=SCORING_METRIC,
            n_jobs=-1,
            verbose=0,
            refit=True,
        )

    search.fit(X_train, y_train)
    logger.info(f"    Best params: {search.best_params_}")
    logger.info(f"    CV {SCORING_METRIC}: {search.best_score_:.4f}")
    return search.best_estimator_


# ---------------------------------------------------------------------------
# Full Training Pipeline
# ---------------------------------------------------------------------------

@timer
def run_training_pipeline(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> tuple[dict, dict, str]:
    """
    Train all models in the registry and evaluate them on the test set.

    Args:
        X_train: Scaled training features.
        X_test:  Scaled test features.
        y_train: Training labels.
        y_test:  Test labels.

    Returns:
        Tuple of (trained_models, all_results, best_model_name).
    """
    logger.info("=" * 70)
    logger.info("STARTING MODEL TRAINING PIPELINE")
    logger.info("=" * 70)

    registry = get_model_registry()
    trained_models: dict = {}
    all_results: dict = {}

    for model_name, estimator in registry.items():
        logger.info(f"\n[{model_name}]")
        try:
            fitted_model = train_single_model(model_name, estimator, X_train, y_train)
            trained_models[model_name] = fitted_model
            metrics = evaluate_model(fitted_model, X_test, y_test, model_name)
            all_results[model_name] = metrics
        except Exception as exc:
            logger.error(f"  ERROR training {model_name}: {exc}")

    return trained_models, all_results


# ---------------------------------------------------------------------------
# Save Best Model
# ---------------------------------------------------------------------------

def save_best_model(model, path: Path = MODEL_PATH) -> None:
    """
    Persist the best trained model to disk using joblib.

    Args:
        model: Fitted scikit-learn estimator to save.
        path: Output path for the model file.
    """
    ensure_dir(path.parent)
    joblib.dump(model, path)
    logger.info(f"✅ Best model saved to: {path}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Main entry point for the training script.
    Runs the full preprocessing + training + evaluation + persistence pipeline.
    """
    logger.info("\n" + "🚀 " * 20)
    logger.info("STUDENT PLACEMENT PREDICTOR — TRAINING PIPELINE")
    logger.info("🚀 " * 20 + "\n")

    # Step 1: Preprocess
    X_train, X_test, y_train, y_test, scaler, val_report = run_preprocessing_pipeline(
        save_scaler=True
    )
    logger.info(f"\nDataset shape       : {val_report['shape']}")
    logger.info(f"Total missing values: {val_report['total_missing']}")
    logger.info(f"Duplicate rows      : {val_report['n_duplicates']}")
    logger.info(f"Target distribution : {val_report['target_distribution']}")

    # Step 2: Train
    trained_models, all_results = run_training_pipeline(X_train, X_test, y_train, y_test)

    # Step 3: Comparison table
    comparison_df = build_comparison_table(all_results)

    # Step 4: Select best model
    best_name, best_model, best_metrics = select_best_model(trained_models, all_results)

    # Step 5: Print summary
    print_evaluation_summary(best_name, best_metrics, comparison_df)

    # Step 6: Save model
    save_best_model(best_model)

    logger.info("\n" + "✅ " * 20)
    logger.info("TRAINING COMPLETE — All artifacts saved to model/")
    logger.info("✅ " * 20)
    logger.info("\nNext step: Run the Streamlit app with:")
    logger.info("  streamlit run app.py\n")


if __name__ == "__main__":
    main()
