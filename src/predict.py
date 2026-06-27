"""
predict.py — Prediction Module & CLI
======================================
Student Placement Predictor | ML Project
Loads trained model artifacts and performs single / batch predictions.

CLI Usage:
    python src/predict.py
    python src/predict.py --batch data/sample_batch.csv

Author: Student Placement Predictor Team
Version: 1.0.0
"""

import sys
import argparse
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Optional

# Ensure project root is on sys.path when running as a script
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    MODEL_PATH,
    SCALER_PATH,
    FEATURE_COLUMNS,
    FEATURE_RANGES,
    TARGET_POSITIVE_LABEL,
    TARGET_NEGATIVE_LABEL,
)
from src.utils import get_logger, check_required_file, confidence_label, get_recommendation

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Artifact Loading
# ---------------------------------------------------------------------------

def load_artifacts(
    model_path: Optional[Path] = None,
    scaler_path: Optional[Path] = None,
) -> tuple:
    """
    Load the trained model and scaler from disk.

    Args:
        model_path:  Optional override for the model file path.
        scaler_path: Optional override for the scaler file path.

    Returns:
        Tuple of (model, scaler).

    Raises:
        FileNotFoundError: If either artifact file does not exist.
    """
    m_path = model_path or MODEL_PATH
    s_path = scaler_path or SCALER_PATH

    check_required_file(m_path, "placement_model.pkl")
    check_required_file(s_path, "scaler.pkl")

    model = joblib.load(m_path)
    scaler = joblib.load(s_path)

    logger.info(f"Model loaded from  : {m_path}")
    logger.info(f"Scaler loaded from : {s_path}")
    logger.info(f"Model type         : {type(model).__name__}")

    return model, scaler


# ---------------------------------------------------------------------------
# Input Validation
# ---------------------------------------------------------------------------

def validate_input(input_dict: dict) -> dict:
    """
    Validate and coerce a single prediction input dictionary.

    Checks:
        - All required features are present.
        - All values are numeric.
        - Values fall within expected ranges (with a warning, not an error).

    Args:
        input_dict: Dictionary mapping feature_name → value.

    Returns:
        Validated and type-coerced input dictionary.

    Raises:
        ValueError: If a required feature is missing or has a non-numeric value.
    """
    validated: dict = {}

    for feature in FEATURE_COLUMNS:
        if feature not in input_dict:
            raise ValueError(f"Missing required feature: '{feature}'")

        value = input_dict[feature]
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"Feature '{feature}' must be numeric. Got: {repr(value)}"
            )

        # Range check (warn only)
        f_range = FEATURE_RANGES.get(feature, {})
        f_min = f_range.get("min", -np.inf)
        f_max = f_range.get("max", np.inf)
        if not (f_min <= value <= f_max):
            logger.warning(
                f"Feature '{feature}' value {value} is outside expected range "
                f"[{f_min}, {f_max}]."
            )

        validated[feature] = value

    return validated


# ---------------------------------------------------------------------------
# Single Prediction
# ---------------------------------------------------------------------------

def predict_single(
    input_dict: dict,
    model=None,
    scaler=None,
) -> dict:
    """
    Predict placement status for a single student profile.

    Args:
        input_dict: Dictionary of feature values.
        model:  Optional pre-loaded model (loads from disk if None).
        scaler: Optional pre-loaded scaler (loads from disk if None).

    Returns:
        Result dictionary with keys:
            prediction, probability_placed, probability_not_placed,
            confidence_label, confidence_emoji, recommendation.
    """
    if model is None or scaler is None:
        model, scaler = load_artifacts()

    # Validate input
    validated = validate_input(input_dict)

    # Build feature vector in correct column order
    feature_vector = np.array([[validated[col] for col in FEATURE_COLUMNS]])

    # Scale
    feature_scaled = scaler.transform(feature_vector)

    # Predict
    prediction_int = int(model.predict(feature_scaled)[0])
    prediction_label = TARGET_POSITIVE_LABEL if prediction_int == 1 else TARGET_NEGATIVE_LABEL

    # Probability
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(feature_scaled)[0]
        prob_placed = float(proba[1])
        prob_not_placed = float(proba[0])
    else:
        # SVM without probability: use decision function
        score = model.decision_function(feature_scaled)[0]
        prob_placed = float(1 / (1 + np.exp(-score)))  # sigmoid
        prob_not_placed = 1.0 - prob_placed

    # Confidence info
    dominant_prob = prob_placed if prediction_int == 1 else prob_not_placed
    conf_label, conf_emoji = confidence_label(dominant_prob)

    result = {
        "prediction": prediction_label,
        "prediction_code": prediction_int,
        "probability_placed": round(prob_placed, 4),
        "probability_not_placed": round(prob_not_placed, 4),
        "confidence": round(dominant_prob, 4),
        "confidence_label": conf_label,
        "confidence_emoji": conf_emoji,
        "recommendation": get_recommendation(prediction_int == 1, dominant_prob),
    }

    logger.info(
        f"Prediction: {prediction_label} | "
        f"Prob(Placed)={prob_placed:.4f} | "
        f"Confidence: {conf_label}"
    )
    return result


# ---------------------------------------------------------------------------
# Batch Prediction
# ---------------------------------------------------------------------------

def predict_batch(
    df: pd.DataFrame,
    model=None,
    scaler=None,
) -> pd.DataFrame:
    """
    Perform predictions for a batch of student records.

    Args:
        df: DataFrame containing all feature columns.
        model:  Optional pre-loaded model.
        scaler: Optional pre-loaded scaler.

    Returns:
        Input DataFrame with additional columns:
            prediction, probability_placed, probability_not_placed, confidence.
    """
    if model is None or scaler is None:
        model, scaler = load_artifacts()

    # Validate columns
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Batch DataFrame is missing columns: {missing}")

    X = df[FEATURE_COLUMNS].copy()
    X_scaled = scaler.transform(X)

    predictions = model.predict(X_scaled)
    labels = [
        TARGET_POSITIVE_LABEL if p == 1 else TARGET_NEGATIVE_LABEL
        for p in predictions
    ]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)
        prob_placed = proba[:, 1]
        prob_not_placed = proba[:, 0]
    else:
        scores = model.decision_function(X_scaled)
        prob_placed = 1 / (1 + np.exp(-scores))
        prob_not_placed = 1.0 - prob_placed

    result_df = df.copy()
    result_df["prediction"] = labels
    result_df["probability_placed"] = prob_placed.round(4)
    result_df["probability_not_placed"] = prob_not_placed.round(4)
    result_df["confidence"] = np.where(
        predictions == 1, prob_placed, prob_not_placed
    ).round(4)

    logger.info(f"Batch prediction complete | {len(result_df)} records processed.")
    return result_df


# ---------------------------------------------------------------------------
# CLI Interface
# ---------------------------------------------------------------------------

def cli_interactive() -> None:
    """Run an interactive CLI prediction session."""
    print("\n" + "=" * 60)
    print("  🎓 Student Placement Predictor — CLI Mode")
    print("=" * 60)

    try:
        model, scaler = load_artifacts()
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)

    print("\nEnter student details (press Ctrl+C to exit):\n")

    input_data: dict = {}
    prompts = {
        "study_hours":           "Study hours per day (0–24): ",
        "attendance":            "Attendance percentage (0–100): ",
        "sleep_hours":           "Sleep hours per day (0–12): ",
        "internet_usage":        "Internet usage hours/day (0–24): ",
        "assignments_completed": "Assignments completed (0–20): ",
        "previous_score":        "Previous academic score (0–100): ",
        "exam_score":            "Exam score (0–100): ",
    }

    for feature, prompt in prompts.items():
        while True:
            try:
                raw = input(f"  {prompt}")
                input_data[feature] = float(raw)
                break
            except ValueError:
                print("  ⚠️  Please enter a valid number.")

    try:
        result = predict_single(input_data, model=model, scaler=scaler)
    except Exception as exc:
        print(f"\n❌ Prediction failed: {exc}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  📊 PREDICTION RESULT")
    print("=" * 60)
    print(f"  Placement Status   : {result['prediction']}")
    print(f"  Prob (Placed)      : {result['probability_placed']:.4f} ({result['probability_placed']*100:.2f}%)")
    print(f"  Prob (Not Placed)  : {result['probability_not_placed']:.4f} ({result['probability_not_placed']*100:.2f}%)")
    print(f"  Confidence         : {result['confidence_emoji']} {result['confidence_label']} ({result['confidence']*100:.2f}%)")
    print(f"\n  💡 Recommendation:")
    print(f"  {result['recommendation']}")
    print("=" * 60 + "\n")


def main() -> None:
    """Entry point for the prediction CLI."""
    parser = argparse.ArgumentParser(
        description="Student Placement Predictor — Prediction CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--batch",
        type=str,
        help="Path to a CSV file for batch predictions.",
        default=None,
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output path for batch prediction results CSV.",
        default="predictions_output.csv",
    )
    args = parser.parse_args()

    if args.batch:
        batch_path = Path(args.batch)
        if not batch_path.is_file():
            print(f"❌ Batch file not found: {batch_path}")
            sys.exit(1)

        df = pd.read_csv(batch_path)
        try:
            result_df = predict_batch(df)
        except Exception as exc:
            print(f"❌ Batch prediction failed: {exc}")
            sys.exit(1)

        output_path = Path(args.output)
        result_df.to_csv(output_path, index=False)
        print(f"✅ Batch predictions saved to: {output_path}")
    else:
        cli_interactive()


if __name__ == "__main__":
    main()
