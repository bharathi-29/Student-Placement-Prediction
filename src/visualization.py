"""
visualization.py — Reusable Plotly Visualization Functions
===========================================================
Student Placement Predictor | ML Project
All chart-generating functions used in training, evaluation, and the Streamlit app.

Author: Student Placement Predictor Team
Version: 1.0.0
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import roc_curve, auc, confusion_matrix

from src.config import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    PLOT_THEME,
    COLORSCALE,
    PRIMARY_COLOR,
    SECONDARY_COLOR,
    ACCENT_COLOR,
)
from src.utils import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Color Palette
# ---------------------------------------------------------------------------
PALETTE = [
    "#6C63FF", "#FF6584", "#43E97B", "#F9A825",
    "#26C6DA", "#EF5350", "#AB47BC", "#FFA726",
]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _apply_dark_theme(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply consistent dark theme styling to a Plotly figure."""
    fig.update_layout(
        template=PLOT_THEME,
        title={
            "text": title,
            "font": {"size": 20, "color": "#FFFFFF", "family": "Inter, sans-serif"},
            "x": 0.5,
            "xanchor": "center",
        },
        paper_bgcolor="rgba(15,17,26,0.0)",
        plot_bgcolor="rgba(15,17,26,0.0)",
        font={"family": "Inter, sans-serif", "color": "#CCCCCC"},
        margin={"t": 70, "b": 50, "l": 60, "r": 30},
        legend={"bgcolor": "rgba(0,0,0,0.3)", "bordercolor": "#444", "borderwidth": 1},
    )
    return fig


# ---------------------------------------------------------------------------
# 1. Correlation Heatmap
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Generate an interactive correlation heatmap for numeric features.

    Args:
        df: DataFrame containing feature columns.

    Returns:
        Plotly Figure object.
    """
    numeric_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    corr = df[numeric_cols].corr().round(3)

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            colorscale="RdBu",
            zmid=0,
            text=corr.values.round(2),
            texttemplate="%{text}",
            textfont={"size": 11},
            hoverongaps=False,
        )
    )
    fig = _apply_dark_theme(fig, "Feature Correlation Heatmap")
    fig.update_layout(height=500)
    logger.debug("Generated correlation heatmap.")
    return fig


# ---------------------------------------------------------------------------
# 2. Feature Distribution Plots
# ---------------------------------------------------------------------------

def plot_feature_distributions(df: pd.DataFrame) -> go.Figure:
    """
    Generate a grid of histograms for all feature columns, colored by target.

    Args:
        df: Cleaned DataFrame with numeric target column.

    Returns:
        Plotly Figure (2-row grid).
    """
    n_cols = 4
    n_rows = int(np.ceil(len(FEATURE_COLUMNS) / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=FEATURE_COLUMNS)

    for idx, col in enumerate(FEATURE_COLUMNS):
        row = idx // n_cols + 1
        col_pos = idx % n_cols + 1

        for label, color, name in [
            (1, PRIMARY_COLOR, "Placed"),
            (0, SECONDARY_COLOR, "Not Placed"),
        ]:
            subset = df[df[TARGET_COLUMN] == label][col]
            fig.add_trace(
                go.Histogram(
                    x=subset,
                    name=name,
                    marker_color=color,
                    opacity=0.75,
                    showlegend=(idx == 0),
                    legendgroup=name,
                    nbinsx=30,
                ),
                row=row,
                col=col_pos,
            )

    fig = _apply_dark_theme(fig, "Feature Distributions by Placement Status")
    fig.update_layout(barmode="overlay", height=420)
    logger.debug("Generated feature distribution plots.")
    return fig


# ---------------------------------------------------------------------------
# 3. Target Distribution
# ---------------------------------------------------------------------------

def plot_target_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Plot the placement status class distribution as a donut chart.

    Args:
        df: DataFrame with numeric TARGET_COLUMN.

    Returns:
        Plotly Figure.
    """
    counts = df[TARGET_COLUMN].value_counts()
    labels = ["Placed" if i == 1 else "Not Placed" for i in counts.index]

    fig = go.Figure(
        data=go.Pie(
            labels=labels,
            values=counts.values,
            hole=0.55,
            marker={"colors": [ACCENT_COLOR, SECONDARY_COLOR], "line": {"width": 2, "color": "#222"}},
            textinfo="label+percent",
            textfont={"size": 14},
        )
    )
    fig.add_annotation(
        text=f"Total<br>{len(df):,}",
        x=0.5, y=0.5,
        font={"size": 16, "color": "#FFFFFF"},
        showarrow=False,
    )
    fig = _apply_dark_theme(fig, "Placement Status Distribution")
    fig.update_layout(height=400)
    logger.debug("Generated target distribution chart.")
    return fig


# ---------------------------------------------------------------------------
# 4. Box Plots
# ---------------------------------------------------------------------------

def plot_boxplots(df: pd.DataFrame) -> go.Figure:
    """
    Generate box plots for all features, grouped by placement status.

    Args:
        df: Cleaned DataFrame.

    Returns:
        Plotly Figure.
    """
    n_cols = 4
    n_rows = int(np.ceil(len(FEATURE_COLUMNS) / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=FEATURE_COLUMNS)

    for idx, col in enumerate(FEATURE_COLUMNS):
        row = idx // n_cols + 1
        col_pos = idx % n_cols + 1

        for label, color, name in [
            (1, PRIMARY_COLOR, "Placed"),
            (0, SECONDARY_COLOR, "Not Placed"),
        ]:
            subset = df[df[TARGET_COLUMN] == label][col]
            fig.add_trace(
                go.Box(
                    y=subset,
                    name=name,
                    marker_color=color,
                    showlegend=(idx == 0),
                    legendgroup=name,
                    boxmean=True,
                ),
                row=row,
                col=col_pos,
            )

    fig = _apply_dark_theme(fig, "Feature Box Plots by Placement Status")
    fig.update_layout(height=420, boxmode="group")
    logger.debug("Generated box plots.")
    return fig


# ---------------------------------------------------------------------------
# 5. Confusion Matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "") -> go.Figure:
    """
    Generate an annotated confusion matrix heatmap.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        model_name: Optional model name for the title.

    Returns:
        Plotly Figure.
    """
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Not Placed", "Placed"]
    annotations = []

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annotations.append(
                dict(
                    text=str(cm[i, j]),
                    x=labels[j],
                    y=labels[i],
                    xref="x",
                    yref="y",
                    showarrow=False,
                    font={"size": 20, "color": "white", "family": "Inter"},
                )
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale=[[0, "#1a1a2e"], [0.5, "#6C63FF"], [1, "#43E97B"]],
            showscale=True,
            hoverongaps=False,
        )
    )
    fig.update_layout(annotations=annotations)
    title = f"Confusion Matrix — {model_name}" if model_name else "Confusion Matrix"
    fig = _apply_dark_theme(fig, title)
    fig.update_layout(height=400, xaxis_title="Predicted", yaxis_title="Actual")
    logger.debug(f"Generated confusion matrix for {model_name}.")
    return fig


# ---------------------------------------------------------------------------
# 6. ROC Curve
# ---------------------------------------------------------------------------

def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: dict[str, np.ndarray],
) -> go.Figure:
    """
    Plot ROC curves for one or multiple models.

    Args:
        y_true: Ground truth binary labels.
        y_scores: Dict mapping model name → predicted probabilities.

    Returns:
        Plotly Figure with all ROC curves overlaid.
    """
    fig = go.Figure()

    # Diagonal reference
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            line={"dash": "dash", "color": "#555", "width": 1},
            name="Random Classifier",
            showlegend=True,
        )
    )

    for idx, (model_name, y_score) in enumerate(y_scores.items()):
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        color = PALETTE[idx % len(PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{model_name} (AUC = {roc_auc:.3f})",
                line={"color": color, "width": 2},
            )
        )

    fig = _apply_dark_theme(fig, "ROC Curves — Model Comparison")
    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=500,
    )
    logger.debug("Generated ROC curve plot.")
    return fig


# ---------------------------------------------------------------------------
# 7. Feature Importance
# ---------------------------------------------------------------------------

def plot_feature_importance(importances: np.ndarray, model_name: str = "") -> go.Figure:
    """
    Generate a horizontal bar chart of feature importances.

    Args:
        importances: Array of feature importance values (aligned with FEATURE_COLUMNS).
        model_name: Optional model name for the title.

    Returns:
        Plotly Figure.
    """
    sorted_idx = np.argsort(importances)
    sorted_features = [FEATURE_COLUMNS[i] for i in sorted_idx]
    sorted_importances = importances[sorted_idx]

    colors = [
        f"rgba(108,99,255,{0.4 + 0.6 * v / (max(sorted_importances) + 1e-9)})"
        for v in sorted_importances
    ]

    fig = go.Figure(
        go.Bar(
            x=sorted_importances,
            y=sorted_features,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.4f}" for v in sorted_importances],
            textposition="outside",
        )
    )
    title = f"Feature Importance — {model_name}" if model_name else "Feature Importance"
    fig = _apply_dark_theme(fig, title)
    fig.update_layout(height=400, xaxis_title="Importance Score", yaxis_title="Feature")
    logger.debug(f"Generated feature importance chart for {model_name}.")
    return fig


# ---------------------------------------------------------------------------
# 8. Model Comparison Charts
# ---------------------------------------------------------------------------

def plot_model_comparison(results_df: pd.DataFrame, metric: str) -> go.Figure:
    """
    Generate a bar chart comparing models on a given metric.

    Args:
        results_df: DataFrame with model names as index and metrics as columns.
        metric: Metric column name to plot (e.g., 'accuracy', 'f1').

    Returns:
        Plotly Figure.
    """
    df_sorted = results_df.sort_values(metric, ascending=False).reset_index()
    model_col = df_sorted.columns[0]

    colors = [
        PRIMARY_COLOR if i == 0 else f"rgba(108,99,255,{0.5 - i * 0.05})"
        for i in range(len(df_sorted))
    ]

    fig = go.Figure(
        go.Bar(
            x=df_sorted[model_col],
            y=df_sorted[metric],
            marker_color=colors,
            text=df_sorted[metric].round(4),
            textposition="outside",
        )
    )
    title = f"Model Comparison — {metric.replace('_', ' ').title()}"
    fig = _apply_dark_theme(fig, title)
    fig.update_layout(
        height=420,
        xaxis_title="Model",
        yaxis_title=metric.replace("_", " ").title(),
        yaxis_range=[0, min(1.05, df_sorted[metric].max() + 0.05)],
    )
    logger.debug(f"Generated model comparison chart for metric: {metric}.")
    return fig


def plot_all_metrics_comparison(results_df: pd.DataFrame) -> go.Figure:
    """
    Generate a grouped bar chart comparing all models across all metrics.

    Args:
        results_df: DataFrame with models as index and metrics as columns.

    Returns:
        Plotly Figure.
    """
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    available_metrics = [m for m in metrics if m in results_df.columns]
    df_reset = results_df.reset_index()
    model_col = df_reset.columns[0]

    fig = go.Figure()
    for idx, metric in enumerate(available_metrics):
        fig.add_trace(
            go.Bar(
                name=metric.replace("_", " ").title(),
                x=df_reset[model_col],
                y=df_reset[metric],
                marker_color=PALETTE[idx % len(PALETTE)],
                text=df_reset[metric].round(3),
                textposition="outside",
            )
        )

    fig = _apply_dark_theme(fig, "Comprehensive Model Metrics Comparison")
    fig.update_layout(
        barmode="group",
        height=500,
        xaxis_title="Model",
        yaxis_title="Score",
        yaxis_range=[0, 1.1],
    )
    logger.debug("Generated all-metrics comparison chart.")
    return fig


# ---------------------------------------------------------------------------
# 9. Scatter Plot Matrix (Pair Plot)
# ---------------------------------------------------------------------------

def plot_scatter_matrix(df: pd.DataFrame) -> go.Figure:
    """
    Generate a scatter plot matrix for feature relationships.

    Args:
        df: Cleaned DataFrame with numeric target.

    Returns:
        Plotly Figure.
    """
    color_map = {1: PRIMARY_COLOR, 0: SECONDARY_COLOR}
    label_map = {1: "Placed", 0: "Not Placed"}

    df_plot = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    df_plot["Status"] = df_plot[TARGET_COLUMN].map(label_map)

    fig = px.scatter_matrix(
        df_plot,
        dimensions=FEATURE_COLUMNS,
        color="Status",
        color_discrete_map={"Placed": PRIMARY_COLOR, "Not Placed": SECONDARY_COLOR},
        opacity=0.5,
    )
    fig = _apply_dark_theme(fig, "Feature Scatter Matrix")
    fig.update_traces(diagonal_visible=False, showupperhalf=False)
    fig.update_layout(height=700)
    return fig


# ---------------------------------------------------------------------------
# 10. Prediction Confidence Gauge
# ---------------------------------------------------------------------------

def plot_confidence_gauge(probability: float, label: str) -> go.Figure:
    """
    Render a speedometer-style gauge chart for prediction confidence.

    Args:
        probability: Probability value between 0 and 1.
        label: Prediction label ("Placed" or "Not Placed").

    Returns:
        Plotly Figure.
    """
    color = ACCENT_COLOR if label == "Placed" else SECONDARY_COLOR

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=round(probability * 100, 2),
            number={"suffix": "%", "font": {"size": 36, "color": color}},
            delta={"reference": 50, "increasing": {"color": ACCENT_COLOR}, "decreasing": {"color": SECONDARY_COLOR}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#555"},
                "bar": {"color": color, "thickness": 0.25},
                "bgcolor": "rgba(0,0,0,0.2)",
                "borderwidth": 2,
                "bordercolor": "#444",
                "steps": [
                    {"range": [0, 40], "color": "rgba(255,101,132,0.2)"},
                    {"range": [40, 60], "color": "rgba(249,168,37,0.15)"},
                    {"range": [60, 80], "color": "rgba(67,233,123,0.15)"},
                    {"range": [80, 100], "color": "rgba(67,233,123,0.25)"},
                ],
                "threshold": {
                    "line": {"color": "#FFFFFF", "width": 3},
                    "thickness": 0.8,
                    "value": probability * 100,
                },
            },
            title={"text": f"Confidence: {label}", "font": {"size": 16, "color": "#CCCCCC"}},
        )
    )
    fig.update_layout(
        height=280,
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": "#CCCCCC"},
        margin={"t": 40, "b": 10, "l": 30, "r": 30},
    )
    return fig
