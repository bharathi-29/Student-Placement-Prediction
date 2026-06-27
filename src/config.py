"""
config.py — Central Configuration Module
=========================================
Student Placement Predictor | ML Project
All project-wide constants, paths, feature definitions, and hyperparameter grids.

Author: Student Placement Predictor Team
Version: 1.0.0
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project Root
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Directory Paths
# ---------------------------------------------------------------------------
DATA_DIR: Path = PROJECT_ROOT / "data"
MODEL_DIR: Path = PROJECT_ROOT / "model"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
SCREENSHOTS_DIR: Path = PROJECT_ROOT / "screenshots"
SRC_DIR: Path = PROJECT_ROOT / "src"

# ---------------------------------------------------------------------------
# File Paths
# ---------------------------------------------------------------------------
DATASET_PATH: Path = DATA_DIR / "student_dataset_10000_rows.csv"
MODEL_PATH: Path = MODEL_DIR / "placement_model.pkl"
SCALER_PATH: Path = MODEL_DIR / "scaler.pkl"
STYLE_PATH: Path = ASSETS_DIR / "style.css"
LOGO_PATH: Path = ASSETS_DIR / "logo.png"
BANNER_PATH: Path = ASSETS_DIR / "banner.png"

# ---------------------------------------------------------------------------
# Dataset Configuration
# ---------------------------------------------------------------------------
TARGET_COLUMN: str = "placement_status"
TARGET_POSITIVE_LABEL: str = "Placed"
TARGET_NEGATIVE_LABEL: str = "Not Placed"

FEATURE_COLUMNS: list[str] = [
    "study_hours",
    "attendance",
    "sleep_hours",
    "internet_usage",
    "assignments_completed",
    "previous_score",
    "exam_score",
]

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "study_hours": "Average study hours per day",
    "attendance": "Attendance percentage (%)",
    "sleep_hours": "Average sleep hours per day",
    "internet_usage": "Daily internet usage (hours)",
    "assignments_completed": "Number of assignments completed",
    "previous_score": "Previous academic score (%)",
    "exam_score": "Current examination score (%)",
}

FEATURE_RANGES: dict[str, dict] = {
    "study_hours":           {"min": 0.0,  "max": 24.0,  "step": 0.5,  "default": 6.0},
    "attendance":            {"min": 0,    "max": 100,   "step": 1,    "default": 75},
    "sleep_hours":           {"min": 0.0,  "max": 12.0,  "step": 0.5,  "default": 7.0},
    "internet_usage":        {"min": 0.0,  "max": 24.0,  "step": 0.5,  "default": 3.0},
    "assignments_completed": {"min": 0,    "max": 20,    "step": 1,    "default": 10},
    "previous_score":        {"min": 0.0,  "max": 100.0, "step": 0.5,  "default": 65.0},
    "exam_score":            {"min": 0.0,  "max": 100.0, "step": 0.5,  "default": 70.0},
}

# ---------------------------------------------------------------------------
# Train / Test Split
# ---------------------------------------------------------------------------
TEST_SIZE: float = 0.20
RANDOM_STATE: int = 42
STRATIFY: bool = True

# ---------------------------------------------------------------------------
# Model Names
# ---------------------------------------------------------------------------
MODEL_NAMES: list[str] = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "K-Nearest Neighbors",
    "Support Vector Machine",
    "Gradient Boosting",
    "Extra Trees",
    "AdaBoost",
]

# ---------------------------------------------------------------------------
# Best-Model Selection Metric
# ---------------------------------------------------------------------------
BEST_MODEL_METRIC: str = "roc_auc"   # options: accuracy, f1, roc_auc, precision, recall

# ---------------------------------------------------------------------------
# Hyperparameter Grids
# ---------------------------------------------------------------------------
PARAM_GRIDS: dict[str, dict] = {
    "Logistic Regression": {
        "C": [0.01, 0.1, 1, 10, 100],
        "solver": ["lbfgs", "liblinear"],
        "max_iter": [500],
    },
    "Decision Tree": {
        "max_depth": [None, 5, 10, 15, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "criterion": ["gini", "entropy"],
    },
    "Random Forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    },
    "K-Nearest Neighbors": {
        "n_neighbors": [3, 5, 7, 9, 11],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"],
    },
    "Support Vector Machine": {
        "C": [0.1, 1, 10],
        "kernel": ["rbf", "linear"],
        "gamma": ["scale", "auto"],
    },
    "Gradient Boosting": {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [3, 5, 7],
        "subsample": [0.8, 1.0],
    },
    "Extra Trees": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
    },
    "AdaBoost": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.5, 1.0, 1.5],
    },
}

# Models to use RandomizedSearchCV (computationally heavy) vs GridSearchCV
RANDOMIZED_SEARCH_MODELS: set[str] = {
    "Random Forest",
    "Gradient Boosting",
    "Extra Trees",
}
RANDOMIZED_SEARCH_ITER: int = 20

# ---------------------------------------------------------------------------
# Cross Validation
# ---------------------------------------------------------------------------
CV_FOLDS: int = 5
SCORING_METRIC: str = "f1"

# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------
EVAL_METRICS: list[str] = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
]

# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
PLOT_THEME: str = "plotly_dark"
COLORSCALE: str = "Viridis"
PRIMARY_COLOR: str = "#6C63FF"
SECONDARY_COLOR: str = "#FF6584"
ACCENT_COLOR: str = "#43E97B"

# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------
APP_TITLE: str = "Student Placement Predictor"
APP_SUBTITLE: str = "AI-Powered Placement Prediction System"
APP_VERSION: str = "1.0.0"
APP_AUTHOR: str = "ML Engineering Team"
PAGE_ICON: str = "🎓"
LAYOUT: str = "wide"

# Confidence thresholds
HIGH_CONFIDENCE_THRESHOLD: float = 0.80
MEDIUM_CONFIDENCE_THRESHOLD: float = 0.60

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = "INFO"
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
