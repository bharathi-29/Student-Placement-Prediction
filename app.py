"""
app.py — Streamlit Web Application
=====================================
Student Placement Predictor | ML Project
Interactive prediction interface with dark glassmorphism design.

Run:
    streamlit run app.py

Author: Student Placement Predictor Team
Version: 1.0.0
"""

import sys
import io
import warnings
from pathlib import Path

# Ensure src/ is importable
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    APP_TITLE,
    APP_SUBTITLE,
    APP_VERSION,
    APP_AUTHOR,
    PAGE_ICON,
    LAYOUT,
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
    FEATURE_RANGES,
    STYLE_PATH,
    LOGO_PATH,
    BANNER_PATH,
    MODEL_PATH,
    SCALER_PATH,
    DATASET_PATH,
    TARGET_COLUMN,
)
from src.utils import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Page Config (MUST be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=PAGE_ICON,
    layout=LAYOUT,
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com",
        "About": f"**{APP_TITLE}** v{APP_VERSION} — {APP_SUBTITLE}",
    },
)


# ─────────────────────────────────────────────────────────────────────────────
# Inject Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
def load_css() -> None:
    if STYLE_PATH.is_file():
        with open(STYLE_PATH, "r") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        # Fallback minimal styles
        st.markdown(
            """
            <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
            html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
            .stApp { background: linear-gradient(135deg,#0A0B14 0%,#0F1020 100%); }
            </style>
            """,
            unsafe_allow_html=True,
        )


load_css()


# ─────────────────────────────────────────────────────────────────────────────
# Cached Resource Loaders
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model_artifacts():
    """Load model and scaler from disk (cached across sessions)."""
    try:
        import joblib
        from src.utils import check_required_file
        check_required_file(MODEL_PATH, "placement_model.pkl")
        check_required_file(SCALER_PATH, "scaler.pkl")
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler, None
    except FileNotFoundError as e:
        return None, None, str(e)
    except Exception as e:
        return None, None, f"Unexpected error loading model: {e}"


@st.cache_data(show_spinner=False)
def load_dataset_cached():
    """Load and cache the raw dataset for analysis pages."""
    try:
        from src.preprocess import load_dataset, clean_dataset
        df_raw = load_dataset()
        df_clean = clean_dataset(df_raw)
        return df_clean, None
    except Exception as e:
        return None, str(e)


# ─────────────────────────────────────────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────────────────────────────────────────
def init_session_state() -> None:
    defaults = {
        "prediction_history": [],
        "last_result": None,
        "form_submitted": False,
        "prediction_count": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar(model, model_error: str | None) -> None:
    with st.sidebar:
        # Logo
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=100)

        st.markdown(
            f"""
            <div style="text-align:center; margin-bottom:8px;">
                <h2 style="color:#6C63FF; margin:4px 0; font-size:18px;">{APP_TITLE}</h2>
                <p style="color:#888; font-size:12px; margin:0;">{APP_SUBTITLE}</p>
                <span style="background:linear-gradient(135deg,#6C63FF,#9B59FF);
                    color:white; padding:2px 10px; border-radius:20px; font-size:11px;">
                    v{APP_VERSION}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        # Model Status
        st.markdown("### 🤖 Model Status")
        if model_error:
            st.error(f"⚠️ Model not loaded.\n\n{model_error}")
            st.info("Run `python src/train.py` to train the model first.")
        else:
            model_name = type(model).__name__
            st.success("✅ Model loaded successfully")
            st.markdown(
                f"""
                <div style="background:rgba(108,99,255,0.08);border:1px solid rgba(108,99,255,0.3);
                    border-radius:10px;padding:12px 16px;">
                    <p style="margin:4px 0;font-size:13px;color:#AAA;">
                        <b style="color:#6C63FF;">Type:</b> {model_name}
                    </p>
                    <p style="margin:4px 0;font-size:13px;color:#AAA;">
                        <b style="color:#6C63FF;">Features:</b> {len(FEATURE_COLUMNS)}
                    </p>
                    <p style="margin:4px 0;font-size:13px;color:#AAA;">
                        <b style="color:#6C63FF;">Classes:</b> Placed / Not Placed
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        # About Project
        with st.expander("📖 About Project", expanded=False):
            st.markdown(
                """
                This **Student Placement Predictor** uses machine learning to predict
                whether a student will be **placed** based on academic and behavioral features.

                **Pipeline:**
                - Data Preprocessing & Validation
                - Feature Scaling (StandardScaler)
                - Multi-model Training & Comparison
                - Hyperparameter Tuning (GridSearchCV / RandomizedSearchCV)
                - Best Model Selection by ROC-AUC
                """
            )

        # Dataset Info
        with st.expander("📊 Dataset Information", expanded=False):
            st.markdown(
                f"""
                | Property | Value |
                |----------|-------|
                | Records  | 10,000 |
                | Features | 7 |
                | Target   | `placement_status` |
                | Split    | 80% Train / 20% Test |
                | Strategy | Stratified |
                """
            )

        # Models Trained
        with st.expander("🧠 Models Trained", expanded=False):
            models = [
                "Logistic Regression", "Decision Tree", "Random Forest",
                "K-Nearest Neighbors", "Support Vector Machine",
                "Gradient Boosting", "Extra Trees", "AdaBoost",
            ]
            for m in models:
                st.markdown(f"• {m}")

        # Prediction Counter
        st.divider()
        col1, col2 = st.columns(2)
        col1.metric("🔮 Predictions", st.session_state["prediction_count"])
        col2.metric("📋 In History", len(st.session_state["prediction_history"]))

        st.divider()

        # Future Enhancements
        with st.expander("🚀 Future Enhancements", expanded=False):
            st.markdown(
                """
                - 🌐 Real-time data integration
                - 🔄 Model retraining pipeline
                - 📱 Mobile-optimized UI
                - 🔐 User authentication
                - 📊 Advanced analytics dashboard
                - 🤖 AutoML integration
                - 🌍 Multi-language support
                """
            )

        st.markdown(
            f"""
            <div style="text-align:center;margin-top:16px;color:#555;font-size:11px;">
                Made with ❤️ by {APP_AUTHOR}<br>
                Powered by Scikit-Learn & Streamlit
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
def render_header() -> None:
    if BANNER_PATH.is_file():
        st.image(str(BANNER_PATH), use_container_width=True)
    else:
        st.markdown(
            f"""
            <div style="background:linear-gradient(135deg,#0F1020 0%,#1A1B3A 100%);
                border:1px solid rgba(108,99,255,0.3);border-radius:16px;
                padding:32px 40px;margin-bottom:24px;text-align:center;">
                <h1 style="color:#6C63FF;font-size:36px;margin:0;">🎓 {APP_TITLE}</h1>
                <p style="color:#888;font-size:16px;margin:8px 0 0;">{APP_SUBTITLE}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Input Form
# ─────────────────────────────────────────────────────────────────────────────
def render_input_form() -> dict | None:
    """Render the student input form and return validated inputs or None."""
    st.markdown(
        """
        <h2 style="color:#6C63FF;font-size:22px;margin-bottom:4px;">
            🎯 Student Profile Input
        </h2>
        <p style="color:#888;font-size:14px;margin-bottom:20px;">
            Enter the student's academic and behavioral details below.
        </p>
        """,
        unsafe_allow_html=True,
    )

    with st.form(key="prediction_form", clear_on_submit=False):
        col1, col2 = st.columns(2, gap="large")

        inputs: dict = {}

        with col1:
            st.markdown("##### 📚 Academic Metrics")

            inputs["study_hours"] = st.slider(
                "Study Hours per Day",
                min_value=float(FEATURE_RANGES["study_hours"]["min"]),
                max_value=float(FEATURE_RANGES["study_hours"]["max"]),
                value=float(FEATURE_RANGES["study_hours"]["default"]),
                step=float(FEATURE_RANGES["study_hours"]["step"]),
                help=FEATURE_DESCRIPTIONS["study_hours"],
                key="study_hours_input",
            )

            inputs["attendance"] = st.slider(
                "Attendance (%)",
                min_value=int(FEATURE_RANGES["attendance"]["min"]),
                max_value=int(FEATURE_RANGES["attendance"]["max"]),
                value=int(FEATURE_RANGES["attendance"]["default"]),
                step=int(FEATURE_RANGES["attendance"]["step"]),
                help=FEATURE_DESCRIPTIONS["attendance"],
                key="attendance_input",
            )

            inputs["previous_score"] = st.slider(
                "Previous Academic Score (%)",
                min_value=float(FEATURE_RANGES["previous_score"]["min"]),
                max_value=float(FEATURE_RANGES["previous_score"]["max"]),
                value=float(FEATURE_RANGES["previous_score"]["default"]),
                step=float(FEATURE_RANGES["previous_score"]["step"]),
                help=FEATURE_DESCRIPTIONS["previous_score"],
                key="previous_score_input",
            )

            inputs["exam_score"] = st.slider(
                "Current Exam Score (%)",
                min_value=float(FEATURE_RANGES["exam_score"]["min"]),
                max_value=float(FEATURE_RANGES["exam_score"]["max"]),
                value=float(FEATURE_RANGES["exam_score"]["default"]),
                step=float(FEATURE_RANGES["exam_score"]["step"]),
                help=FEATURE_DESCRIPTIONS["exam_score"],
                key="exam_score_input",
            )

        with col2:
            st.markdown("##### 🏠 Behavioral & Lifestyle")

            inputs["sleep_hours"] = st.slider(
                "Sleep Hours per Day",
                min_value=float(FEATURE_RANGES["sleep_hours"]["min"]),
                max_value=float(FEATURE_RANGES["sleep_hours"]["max"]),
                value=float(FEATURE_RANGES["sleep_hours"]["default"]),
                step=float(FEATURE_RANGES["sleep_hours"]["step"]),
                help=FEATURE_DESCRIPTIONS["sleep_hours"],
                key="sleep_hours_input",
            )

            inputs["internet_usage"] = st.slider(
                "Internet Usage (hours/day)",
                min_value=float(FEATURE_RANGES["internet_usage"]["min"]),
                max_value=float(FEATURE_RANGES["internet_usage"]["max"]),
                value=float(FEATURE_RANGES["internet_usage"]["default"]),
                step=float(FEATURE_RANGES["internet_usage"]["step"]),
                help=FEATURE_DESCRIPTIONS["internet_usage"],
                key="internet_usage_input",
            )

            inputs["assignments_completed"] = st.slider(
                "Assignments Completed",
                min_value=int(FEATURE_RANGES["assignments_completed"]["min"]),
                max_value=int(FEATURE_RANGES["assignments_completed"]["max"]),
                value=int(FEATURE_RANGES["assignments_completed"]["default"]),
                step=int(FEATURE_RANGES["assignments_completed"]["step"]),
                help=FEATURE_DESCRIPTIONS["assignments_completed"],
                key="assignments_completed_input",
            )

            # Live profile preview
            st.markdown("##### 📋 Profile Preview")
            preview_items = [
                ("📖 Study Hours",     f"{inputs['study_hours']:.1f} hrs/day"),
                ("🏫 Attendance",      f"{inputs['attendance']}%"),
                ("😴 Sleep Hours",     f"{inputs['sleep_hours']:.1f} hrs/day"),
                ("🌐 Internet",        f"{inputs['internet_usage']:.1f} hrs/day"),
                ("📝 Assignments",     str(inputs["assignments_completed"])),
                ("📊 Previous Score",  f"{inputs['previous_score']:.1f}%"),
                ("🎯 Exam Score",      f"{inputs['exam_score']:.1f}%"),
            ]
            preview_html = "<div style='background:rgba(108,99,255,0.06);border:1px solid rgba(108,99,255,0.2);border-radius:10px;padding:12px;'>"
            for label, val in preview_items:
                preview_html += f"<div style='display:flex;justify-content:space-between;padding:3px 0;font-size:13px;'><span style='color:#888;'>{label}</span><span style='color:#EEE;font-weight:500;'>{val}</span></div>"
            preview_html += "</div>"
            st.markdown(preview_html, unsafe_allow_html=True)

        st.markdown("---")

        btn_col1, btn_col2, btn_col3 = st.columns([2, 1, 2])
        with btn_col1:
            predict_btn = st.form_submit_button(
                "🔮 Predict Placement",
                use_container_width=True,
                type="primary",
            )
        with btn_col3:
            reset_btn = st.form_submit_button(
                "🔄 Reset Form",
                use_container_width=True,
                type="secondary",
            )

    if reset_btn:
        # Clear all form-related session state keys
        for key in list(st.session_state.keys()):
            if key.endswith("_input") or key in ("last_result", "form_submitted"):
                del st.session_state[key]
        st.rerun()

    if predict_btn:
        return inputs
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Prediction Result
# ─────────────────────────────────────────────────────────────────────────────
def render_prediction_result(result: dict, inputs: dict) -> None:
    """Render the prediction result card with gauge and recommendation."""
    from src.visualization import plot_confidence_gauge

    placed = result["prediction_code"] == 1
    css_class = "result-placed" if placed else "result-not-placed"
    icon = "🎉" if placed else "❌"
    color = "#43E97B" if placed else "#FF6584"

    st.markdown(
        f"""
        <div class="{css_class}">
            <div style="font-size:56px;">{icon}</div>
            <h2 style="color:{color};font-size:32px;margin:8px 0;">{result['prediction']}</h2>
            <p style="color:#CCC;font-size:15px;margin:0;">
                {result['confidence_emoji']} {result['confidence_label']} &nbsp;|&nbsp;
                Confidence: <strong style="color:{color};">{result['confidence']*100:.1f}%</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # Gauge + Probabilities
    g_col, p_col = st.columns([1.2, 1], gap="large")

    with g_col:
        st.plotly_chart(
            plot_confidence_gauge(result["confidence"], result["prediction"]),
            use_container_width=True,
        )

    with p_col:
        st.markdown("##### 📊 Probability Breakdown")
        st.markdown("---")

        placed_pct = result["probability_placed"] * 100
        not_placed_pct = result["probability_not_placed"] * 100

        st.markdown(f"**🟢 Placed:** {placed_pct:.2f}%")
        st.progress(result["probability_placed"])

        st.markdown(f"**🔴 Not Placed:** {not_placed_pct:.2f}%")
        st.progress(result["probability_not_placed"])

        st.markdown("---")
        st.metric("Confidence Score", f"{result['confidence']*100:.1f}%")

    # Recommendation
    st.markdown("---")
    st.markdown("##### 💡 Personalized Recommendation")
    st.info(result["recommendation"])


# ─────────────────────────────────────────────────────────────────────────────
# Prediction History
# ─────────────────────────────────────────────────────────────────────────────
def render_prediction_history() -> None:
    history = st.session_state.get("prediction_history", [])

    if not history:
        st.info("No predictions yet. Use the **Predict** tab to get started!")
        return

    st.markdown(f"**{len(history)} prediction(s) recorded in this session**")

    df_history = pd.DataFrame(history)
    st.dataframe(
        df_history,
        use_container_width=True,
        height=min(400, 60 + len(df_history) * 40),
    )

    # Download button
    csv_buffer = io.StringIO()
    df_history.to_csv(csv_buffer, index=False)
    st.download_button(
        label="📥 Download History as CSV",
        data=csv_buffer.getvalue(),
        file_name="placement_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state["prediction_history"] = []
        st.session_state["prediction_count"] = 0
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Data Analysis Tab
# ─────────────────────────────────────────────────────────────────────────────
def render_data_analysis(df: pd.DataFrame | None, df_error: str | None) -> None:
    if df_error or df is None:
        st.error(f"Could not load dataset: {df_error}")
        return

    from src.visualization import (
        plot_correlation_heatmap,
        plot_feature_distributions,
        plot_target_distribution,
        plot_boxplots,
    )

    st.markdown("### 📊 Dataset Overview")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Records", f"{len(df):,}")
    m2.metric("Features", len(FEATURE_COLUMNS))
    m3.metric("Placed", int(df[TARGET_COLUMN].sum()))
    m4.metric("Not Placed", int((df[TARGET_COLUMN] == 0).sum()))

    st.markdown("---")

    # Target distribution
    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(plot_target_distribution(df), use_container_width=True)
    with col_r:
        st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)

    st.markdown("---")

    # Feature distributions
    st.plotly_chart(plot_feature_distributions(df), use_container_width=True)

    st.markdown("---")

    # Box plots
    st.plotly_chart(plot_boxplots(df), use_container_width=True)

    st.markdown("---")

    # Raw data sample
    with st.expander("🔍 View Raw Dataset Sample (First 100 Rows)"):
        st.dataframe(df.head(100), use_container_width=True)

    # Summary stats
    with st.expander("📈 Summary Statistics"):
        st.dataframe(df[FEATURE_COLUMNS].describe().round(4), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Model Performance Tab
# ─────────────────────────────────────────────────────────────────────────────
def render_model_performance(model, scaler, df: pd.DataFrame | None) -> None:
    if model is None:
        st.warning("Model not loaded. Please run `python src/train.py` first.")
        return

    st.markdown("### 🧠 Model Evaluation")
    st.info(
        f"**Best Model:** `{type(model).__name__}`  \n"
        "Trained on 80% of the dataset | Evaluated on 20% test split."
    )

    if df is None:
        st.warning("Dataset unavailable — cannot re-evaluate.")
        return

    from src.preprocess import split_data, scale_features
    from src.evaluation import evaluate_model, generate_classification_report
    from src.visualization import plot_confusion_matrix, plot_roc_curve

    with st.spinner("Evaluating model on test set…"):
        try:
            X_train, X_test, y_train, y_test = split_data(df)
            X_train_sc, X_test_sc, _ = scale_features(X_train, X_test, save_scaler=False)

            metrics = evaluate_model(model, X_test_sc, y_test.values, type(model).__name__)
            report = generate_classification_report(model, X_test_sc, y_test.values)

            # Metrics row
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Accuracy",  f"{metrics['accuracy']*100:.2f}%")
            m2.metric("Precision", f"{metrics['precision']*100:.2f}%")
            m3.metric("Recall",    f"{metrics['recall']*100:.2f}%")
            m4.metric("F1 Score",  f"{metrics['f1']*100:.2f}%")
            m5.metric("ROC-AUC",   f"{metrics['roc_auc']:.4f}")

            st.markdown("---")

            # Confusion Matrix + ROC
            c1, c2 = st.columns(2)
            with c1:
                y_pred = model.predict(X_test_sc)
                st.plotly_chart(
                    plot_confusion_matrix(y_test.values, y_pred, type(model).__name__),
                    use_container_width=True,
                )
            with c2:
                if hasattr(model, "predict_proba"):
                    y_score = model.predict_proba(X_test_sc)[:, 1]
                else:
                    y_score = model.decision_function(X_test_sc)
                st.plotly_chart(
                    plot_roc_curve(y_test.values, {type(model).__name__: y_score}),
                    use_container_width=True,
                )

            st.markdown("---")
            st.markdown("##### 📋 Classification Report")
            st.code(report, language="text")

        except Exception as exc:
            st.error(f"Evaluation error: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    model, scaler, model_error = load_model_artifacts()
    df, df_error = load_dataset_cached()

    # Sidebar
    render_sidebar(model, model_error)

    # Header
    render_header()

    # Tabs
    tab_predict, tab_history, tab_analysis, tab_performance = st.tabs([
        "🔮 Predict",
        "📋 History",
        "📊 Data Analysis",
        "🏆 Model Performance",
    ])

    # ── Predict Tab ──────────────────────────────────────────────────────────
    with tab_predict:
        if model_error:
            st.error(
                "⚠️ **Model artifacts not found.**\n\n"
                "Please run the training script first:\n```\npython src/train.py\n```"
            )
        else:
            inputs = render_input_form()

            if inputs is not None:
                with st.spinner("🔮 Analyzing student profile…"):
                    import time

                    progress_bar = st.progress(0)
                    for pct in range(0, 101, 20):
                        time.sleep(0.04)
                        progress_bar.progress(pct)
                    progress_bar.empty()

                    try:
                        from src.predict import predict_single
                        result = predict_single(inputs, model=model, scaler=scaler)

                        st.session_state["last_result"] = result
                        st.session_state["form_submitted"] = True
                        st.session_state["prediction_count"] += 1

                        # Append to history
                        history_row = {**inputs}
                        history_row["Prediction"] = result["prediction"]
                        history_row["Confidence (%)"] = round(result["confidence"] * 100, 2)
                        history_row["Prob Placed (%)"] = round(result["probability_placed"] * 100, 2)
                        history_row["Prob Not Placed (%)"] = round(result["probability_not_placed"] * 100, 2)
                        st.session_state["prediction_history"].append(history_row)

                    except Exception as exc:
                        st.error(f"Prediction failed: {exc}")
                        logger.error(f"Prediction error: {exc}", exc_info=True)

            # Show last result
            if st.session_state.get("last_result"):
                st.markdown("---")
                st.markdown("## 📊 Prediction Result")
                render_prediction_result(
                    st.session_state["last_result"],
                    inputs or {},
                )

    # ── History Tab ──────────────────────────────────────────────────────────
    with tab_history:
        st.markdown("## 📋 Prediction History")
        render_prediction_history()

    # ── Data Analysis Tab ────────────────────────────────────────────────────
    with tab_analysis:
        st.markdown("## 📊 Data Analysis")
        render_data_analysis(df, df_error)

    # ── Model Performance Tab ────────────────────────────────────────────────
    with tab_performance:
        st.markdown("## 🏆 Model Performance")
        render_model_performance(model, scaler, df)


if __name__ == "__main__":
    main()
