"""
preprocess.py — Data Loading & Preprocessing Pipeline
=======================================================
Student Placement Predictor | ML Project
Handles dataset loading, validation, cleaning, scaling, and train-test splitting.

Author: Student Placement Predictor Team
Version: 1.0.0
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Optional

from src.config import (
    DATASET_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TARGET_POSITIVE_LABEL,
    MODEL_DIR,
    SCALER_PATH,
    TEST_SIZE,
    RANDOM_STATE,
    STRATIFY,
)
from src.utils import get_logger, ensure_dir, timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Dataset Loading
# ---------------------------------------------------------------------------

@timer
def load_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the student placement dataset from CSV.

    Args:
        path: Optional custom path to the CSV file. Defaults to DATASET_PATH.

    Returns:
        Raw DataFrame loaded from CSV.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If the dataset is empty.
    """
    dataset_path = path or DATASET_PATH

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at: {dataset_path}\n"
            f"Please ensure the CSV file is placed in the 'data/' directory."
        )

    logger.info(f"Loading dataset from: {dataset_path}")
    df = pd.read_csv(dataset_path)

    if df.empty:
        raise ValueError("Dataset is empty. Please provide a valid CSV file.")

    # Strip whitespace from string columns
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    logger.info(f"Dataset loaded successfully | Shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# Dataset Validation
# ---------------------------------------------------------------------------

def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Validate the dataset for required columns, missing values, and duplicates.

    Args:
        df: Raw DataFrame to validate.

    Returns:
        Dictionary containing validation results and dataset statistics.

    Raises:
        ValueError: If required columns are missing.
    """
    logger.info("Validating dataset...")
    report: dict = {}

    # --- Required columns check ---
    required_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    report["columns_valid"] = True

    # --- Shape ---
    report["shape"] = df.shape
    report["n_rows"] = df.shape[0]
    report["n_cols"] = df.shape[1]

    # --- Data types ---
    report["dtypes"] = df.dtypes.to_dict()

    # --- Missing values ---
    missing = df.isnull().sum()
    report["missing_values"] = missing.to_dict()
    report["total_missing"] = int(missing.sum())
    report["has_missing"] = report["total_missing"] > 0

    # --- Duplicate rows ---
    n_duplicates = int(df.duplicated().sum())
    report["n_duplicates"] = n_duplicates
    report["has_duplicates"] = n_duplicates > 0

    # --- Target distribution ---
    target_counts = df[TARGET_COLUMN].value_counts()
    report["target_distribution"] = target_counts.to_dict()
    report["class_balance"] = (target_counts / len(df) * 100).round(2).to_dict()

    # --- Summary statistics ---
    report["summary_stats"] = df[FEATURE_COLUMNS].describe().to_dict()

    logger.info(
        f"Validation complete | Missing: {report['total_missing']} | "
        f"Duplicates: {n_duplicates} | Target: {target_counts.to_dict()}"
    )
    return report


# ---------------------------------------------------------------------------
# Data Cleaning
# ---------------------------------------------------------------------------

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset by handling missing values and duplicates.

    Strategy:
        - Numeric columns: fill with column median
        - Categorical columns: fill with column mode
        - Remove duplicate rows

    Args:
        df: Raw DataFrame.

    Returns:
        Cleaned DataFrame.
    """
    logger.info("Cleaning dataset...")
    df_clean = df.copy()

    initial_rows = len(df_clean)

    # --- Handle missing values ---
    for col in df_clean.columns:
        if df_clean[col].isnull().any():
            if df_clean[col].dtype in ["float64", "int64", "float32", "int32"]:
                median_val = df_clean[col].median()
                df_clean[col].fillna(median_val, inplace=True)
                logger.info(f"  Filled missing in '{col}' with median ({median_val:.4f})")
            else:
                mode_val = df_clean[col].mode()[0]
                df_clean[col].fillna(mode_val, inplace=True)
                logger.info(f"  Filled missing in '{col}' with mode ('{mode_val}')")

    # --- Remove duplicates ---
    n_before = len(df_clean)
    df_clean.drop_duplicates(inplace=True)
    n_after = len(df_clean)
    if n_before != n_after:
        logger.info(f"  Removed {n_before - n_after} duplicate rows")

    # --- Encode target column ---
    df_clean[TARGET_COLUMN] = (df_clean[TARGET_COLUMN] == TARGET_POSITIVE_LABEL).astype(int)

    logger.info(
        f"Cleaning complete | Rows: {initial_rows} → {len(df_clean)} "
        f"| Target encoded: {TARGET_POSITIVE_LABEL}=1, else=0"
    )
    return df_clean


# ---------------------------------------------------------------------------
# Feature Scaling
# ---------------------------------------------------------------------------

def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    save_scaler: bool = True,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit a StandardScaler on training data and transform both train and test sets.

    Args:
        X_train: Training features DataFrame.
        X_test: Test features DataFrame.
        save_scaler: If True, persist the fitted scaler to SCALER_PATH.

    Returns:
        Tuple of (X_train_scaled, X_test_scaled, fitted_scaler).
    """
    logger.info("Scaling features using StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if save_scaler:
        ensure_dir(MODEL_DIR)
        joblib.dump(scaler, SCALER_PATH)
        logger.info(f"Scaler saved to: {SCALER_PATH}")

    logger.info("Feature scaling complete.")
    return X_train_scaled, X_test_scaled, scaler


# ---------------------------------------------------------------------------
# Train-Test Split
# ---------------------------------------------------------------------------

def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split cleaned DataFrame into training and test sets (80:20 stratified split).

    Args:
        df: Cleaned DataFrame with encoded target column.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    logger.info(f"Splitting data | Test size: {TEST_SIZE} | Random state: {RANDOM_STATE}")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    stratify_arr = y if STRATIFY else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_arr,
    )

    logger.info(
        f"Split complete | Train: {X_train.shape} | Test: {X_test.shape} | "
        f"Train Placed: {y_train.sum()} | Test Placed: {y_test.sum()}"
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Full Preprocessing Pipeline
# ---------------------------------------------------------------------------

@timer
def run_preprocessing_pipeline(
    path: Optional[Path] = None,
    save_scaler: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, dict]:
    """
    Execute the complete preprocessing pipeline end-to-end.

    Steps:
        1. Load dataset
        2. Validate dataset
        3. Clean dataset (handle missing, duplicates, encode target)
        4. Split into train/test sets
        5. Scale features

    Args:
        path: Optional custom dataset path.
        save_scaler: If True, save the fitted scaler to disk.

    Returns:
        Tuple of (X_train_scaled, X_test_scaled, y_train, y_test, scaler, validation_report).
    """
    logger.info("=" * 60)
    logger.info("Starting Preprocessing Pipeline")
    logger.info("=" * 60)

    # Step 1: Load
    df_raw = load_dataset(path)

    # Step 2: Validate
    validation_report = validate_dataset(df_raw)

    # Step 3: Clean
    df_clean = clean_dataset(df_raw)

    # Step 4: Split
    X_train, X_test, y_train, y_test = split_data(df_clean)

    # Step 5: Scale
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_test, save_scaler=save_scaler
    )

    logger.info("=" * 60)
    logger.info("Preprocessing Pipeline Complete")
    logger.info("=" * 60)

    return (
        X_train_scaled,
        X_test_scaled,
        y_train.values,
        y_test.values,
        scaler,
        validation_report,
    )


# ---------------------------------------------------------------------------
# Load Scaler (for inference)
# ---------------------------------------------------------------------------

def load_scaler(path: Optional[Path] = None) -> StandardScaler:
    """
    Load the persisted StandardScaler from disk.

    Args:
        path: Optional custom path to the scaler file.

    Returns:
        Fitted StandardScaler instance.

    Raises:
        FileNotFoundError: If the scaler file does not exist.
    """
    scaler_path = path or SCALER_PATH
    if not scaler_path.is_file():
        raise FileNotFoundError(
            f"Scaler not found at: {scaler_path}. "
            "Run 'python src/train.py' to train and save the model."
        )
    return joblib.load(scaler_path)
