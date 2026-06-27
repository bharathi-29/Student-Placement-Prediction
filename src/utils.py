"""
utils.py — Utility Functions
==============================
Student Placement Predictor | ML Project
Logging setup, directory helpers, timing decorators, and shared utilities.

Author: Student Placement Predictor Team
Version: 1.0.0
"""

import logging
import time
import functools
from pathlib import Path
from typing import Callable, Any

from src.config import LOG_LEVEL, LOG_FORMAT, LOG_DATE_FORMAT


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """
    Create and return a configured logger instance.

    Args:
        name: Logger name (typically __name__ of the calling module).

    Returns:
        Configured Logger instance.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
        logger.addHandler(handler)

    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    return logger


# ---------------------------------------------------------------------------
# Directory Helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: Path) -> Path:
    """
    Create a directory (including parents) if it does not exist.

    Args:
        path: Directory path to create.

    Returns:
        The resolved directory path.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_project_dirs(*paths: Path) -> None:
    """
    Ensure multiple project directories exist.

    Args:
        *paths: Variable number of Path objects to create.
    """
    for p in paths:
        ensure_dir(p)


# ---------------------------------------------------------------------------
# Timing Decorator
# ---------------------------------------------------------------------------

def timer(func: Callable) -> Callable:
    """
    Decorator that logs the elapsed time of a function call.

    Args:
        func: Function to wrap.

    Returns:
        Wrapped function with timing.
    """
    logger = get_logger(func.__module__)

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"⏱  {func.__qualname__} completed in {elapsed:.3f}s")
        return result

    return wrapper


# ---------------------------------------------------------------------------
# File Helpers
# ---------------------------------------------------------------------------

def file_exists(path: Path) -> bool:
    """
    Check if a file exists at the given path.

    Args:
        path: Path to check.

    Returns:
        True if the file exists, False otherwise.
    """
    return path.is_file()


def check_required_file(path: Path, label: str = "") -> None:
    """
    Raise FileNotFoundError if a required file does not exist.

    Args:
        path: Path to check.
        label: Human-readable label for the file (used in error message).

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.is_file():
        name = label or str(path)
        raise FileNotFoundError(
            f"Required file not found: '{name}'\n"
            f"  Expected at: {path}\n"
            f"  Run 'python src/train.py' to generate model artifacts."
        )


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------

def format_percentage(value: float, decimals: int = 2) -> str:
    """
    Format a float (0–1) as a percentage string.

    Args:
        value: Float between 0 and 1.
        decimals: Number of decimal places.

    Returns:
        Formatted percentage string, e.g. '92.34%'.
    """
    return f"{value * 100:.{decimals}f}%"


def format_metric(value: float, decimals: int = 4) -> str:
    """
    Format a metric value as a fixed-decimal string.

    Args:
        value: Metric value.
        decimals: Number of decimal places.

    Returns:
        Formatted metric string.
    """
    return f"{value:.{decimals}f}"


def confidence_label(probability: float) -> tuple[str, str]:
    """
    Map a prediction probability to a human-readable confidence label and emoji.

    Args:
        probability: Prediction probability (0–1).

    Returns:
        Tuple of (label, emoji).
    """
    from src.config import HIGH_CONFIDENCE_THRESHOLD, MEDIUM_CONFIDENCE_THRESHOLD

    if probability >= HIGH_CONFIDENCE_THRESHOLD:
        return "High Confidence", "🟢"
    elif probability >= MEDIUM_CONFIDENCE_THRESHOLD:
        return "Medium Confidence", "🟡"
    else:
        return "Low Confidence", "🔴"


def get_recommendation(placed: bool, probability: float) -> str:
    """
    Generate a personalized recommendation based on the prediction result.

    Args:
        placed: True if predicted as Placed.
        probability: Prediction confidence probability.

    Returns:
        Recommendation string.
    """
    if placed and probability >= 0.80:
        return (
            "🎉 Excellent profile! You have a very strong chance of placement. "
            "Continue maintaining your academic performance and prepare thoroughly "
            "for interviews."
        )
    elif placed and probability >= 0.60:
        return (
            "✅ Good profile! You are likely to get placed. "
            "Focus on improving your weak areas and practice aptitude tests "
            "and coding challenges."
        )
    elif placed:
        return (
            "⚠️ Moderate placement chances. Strengthen your fundamentals, "
            "increase study hours, and work on completing more assignments."
        )
    elif not placed and probability <= 0.40:
        return (
            "❌ Low placement probability. Significant improvement needed. "
            "Increase attendance, study hours, and exam preparation. "
            "Seek mentorship and additional resources."
        )
    else:
        return (
            "⚠️ Borderline placement profile. Focus on boosting exam scores, "
            "attendance, and assignment completion to improve your chances."
        )
