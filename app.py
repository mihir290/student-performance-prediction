"""
Student Performance Prediction System
-------------------------------------
Machine Learning web application built with Streamlit and Scikit-learn.
Predicts a student's final exam score (0-100), letter grade, and pass/at-risk
probability from academic habits and demographic/resource indicators.

Run:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_performance_dataset.csv"
MODEL_CACHE_PATH = BASE_DIR / "best_student_model.joblib"

NUMERIC_FEATURES: List[str] = [
    "study_hours_per_day",
    "attendance_pct",
    "previous_score",
    "assignment_completion_pct",
    "practice_papers_solved",
    "sleep_hours",
]

CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "tutoring",
    "internet_access",
    "extracurricular",
    "parent_education",
]

FEATURE_COLUMNS: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
GRADE_ORDER: List[str] = ["A+", "A", "B", "C", "D", "F"]
PASS_THRESHOLD: float = 45.0

FEATURE_LABELS: Dict[str, str] = {
    "study_hours_per_day": "Study Hours / Day",
    "attendance_pct": "Attendance (%)",
    "previous_score": "Previous Exam Score",
    "assignment_completion_pct": "Assignment Completion (%)",
    "practice_papers_solved": "Practice Papers Solved",
    "sleep_hours": "Sleep Hours / Night",
    "gender": "Gender",
    "tutoring": "Extra Tutoring",
    "internet_access": "Internet Access",
    "extracurricular": "Extracurricular Activities",
    "parent_education": "Parent Education",
}

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom styling for clean, modern academic dashboard look
st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .hero-card {
            background: linear-gradient(135deg, #1e3a8a 0%, #3730a3 55%, #4f46e5 100%);
            padding: 1.6rem 2rem;
            border-radius: 16px;
            color: #ffffff;
            margin-bottom: 1.4rem;
            box-shadow: 0 8px 24px rgba(30, 58, 138, 0.18);
        }
        .hero-card h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.95rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .hero-card p {
            margin: 0;
            font-size: 0.98rem;
            opacity: 0.92;
            color: #e0e7ff;
        }
        .metric-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            text-align: left;
            height: 100%;
        }
        .metric-label {
            font-size: 0.80rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b;
            margin-bottom: 0.25rem;
        }
        .metric-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.2;
        }
        .metric-sub {
            font-size: 0.82rem;
            color: #475569;
            margin-top: 0.2rem;
        }
        .result-banner {
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
            border: 1px solid #e2e8f0;
        }
        .tip-box {
            background: #f8fafc;
            border-left: 4px solid #4f46e5;
            padding: 0.7rem 1rem;
            border-radius: 0 10px 10px 0;
            margin-bottom: 0.55rem;
            color: #1e293b;
            font-size: 0.92rem;
        }
        .sidebar-badge {
            background: #eef2ff;
            color: #3730a3;
            border: 1px solid #c7d2fe;
            border-radius: 8px;
            padding: 0.55rem 0.75rem;
            font-size: 0.82rem;
            line-height: 1.45;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------
def score_to_grade(score: float) -> str:
    """Map a numeric exam score (0-100) to a letter grade."""
    if score >= 90:
        return "A+"
    if score >= 80:
        return "A"
    if score >= 70:
        return "B"
    if score >= 60:
        return "C"
    if score >= PASS_THRESHOLD:
        return "D"
    return "F"


def build_preprocessor() -> ColumnTransformer:
    """Create the scikit-learn preprocessing transformer."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def generate_recommendations(row: Dict[str, object], predicted_score: float) -> List[str]:
    """Produce actionable study tips tailored to the student's inputs."""
    tips: List[str] = []

    study_hrs = float(row["study_hours_per_day"])
    attendance = float(row["attendance_pct"])
    assignments = float(row["assignment_completion_pct"])
    papers = int(row["practice_papers_solved"])
    sleep = float(row["sleep_hours"])

    if study_hrs < 3.5:
        tips.append(
            f"Increase focused daily study time from <strong>{study_hrs:.1f} hrs</strong> to at least "
            "<strong>4.0–5.0 hrs</strong> using 45-minute Pomodoro blocks."
        )
    if attendance < 80:
        tips.append(
            f"Attendance is <strong>{attendance:.1f}%</strong>. Raising it above <strong>85%</strong> "
            "strongly correlates with better concept retention and higher final grades."
        )
    if assignments < 80:
        tips.append(
            f"Complete pending coursework (<strong>{assignments:.1f}%</strong> done). Aim for "
            "<strong>90%+</strong> assignment completion to strengthen internal assessment and revision."
        )
    if papers < 8:
        tips.append(
            f"You've solved <strong>{papers}</strong> practice papers. Solving <strong>8–12 timed mock papers</strong> "
            "improves exam pacing and reduces careless mistakes."
        )
    if sleep < 6.5:
        tips.append(
            f"Average sleep (<strong>{sleep:.1f} hrs</strong>) is below optimal. Target "
            "<strong>7.0–8.0 hrs/night</strong> to boost memory consolidation before exams."
        )
    elif sleep > 8.8:
        tips.append(
            f"Average sleep is <strong>{sleep:.1f} hrs</strong>. Balancing rest around <strong>7.5 hrs</strong> "
            "can free up extra daytime energy for active revision."
        )
    if row["tutoring"] == "No" and predicted_score < 60:
        tips.append(
            "Consider joining <strong>peer study groups or targeted tutoring</strong> for weak chapters "
            "to lift your projected score safely above the pass mark."
        )
    if row["internet_access"] == "No":
        tips.append(
            "Download offline revision notes, textbook PDFs, and past papers whenever "
            "internet access is available."
        )

    if not tips:
        tips.append(
            "Excellent academic routine! Maintain consistency, review weak sub-topics weekly, "
            "and continue solving timed mock exams to secure an <strong>A / A+</strong> grade."
        )
    return tips


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    """Render a styled metric card using HTML/CSS."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer output feature names into readable labels."""
    clean = raw_name.replace("num__", "").replace("cat__", "")
    for key, label in FEATURE_LABELS.items():
        if clean == key:
            return label
        if clean.startswith(f"{key}_"):
            category = clean[len(key) + 1 :]
            return f"{label}: {category}"
    return clean.replace("_", " ").title()


# ---------------------------------------------------------------------------
# Data Loading & Model Training (Cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load the student performance CSV dataset."""
    if not DATA_PATH.exists():
        st.error(f"Dataset not found at `{DATA_PATH}`.")
        st.stop()
    return pd.read_csv(DATA_PATH)


@st.cache_resource(show_spinner="Training ML models on student dataset...")
def train_and_evaluate_models(df: pd.DataFrame) -> Dict[str, object]:
    """Train and benchmark multiple regression models + a pass/fail classifier."""
    X = df[FEATURE_COLUMNS]
    y_reg = df["final_score"].to_numpy()
    y_clf = (df["pass_status"] == "Pass").astype(int).to_numpy()

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.20, random_state=42, stratify=y_clf
    )

    candidate_regressors = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=220, max_depth=12, min_samples_leaf=2, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180, learning_rate=0.06, max_depth=3, random_state=42
        ),
    }

    trained_pipelines: Dict[str, Pipeline] = {}
    metrics_rows: List[Dict[str, object]] = []
    predictions: Dict[str, np.ndarray] = {}

    for name, estimator in candidate_regressors.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_reg_train)
        y_pred = np.clip(pipe.predict(X_test), 0.0, 100.0)

        cv_scores = cross_val_score(pipe, X_train, y_reg_train, cv=5, scoring="r2")
        mae = mean_absolute_error(y_reg_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_reg_test, y_pred)))
        r2 = r2_score(y_reg_test, y_pred)

        trained_pipelines[name] = pipe
        predictions[name] = y_pred
        metrics_rows.append(
            {
                "Model": name,
                "MAE": round(mae, 2),
                "RMSE": round(rmse, 2),
                "R2 Score": round(r2, 4),
                "5-Fold CV R2": round(float(cv_scores.mean()), 4),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("R2 Score", ascending=False).reset_index(drop=True)
    best_model_name = str(metrics_df.loc[0, "Model"])
    best_regressor = trained_pipelines[best_model_name]

    # Train Pass/Fail Classifier
    classifier = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=220,
                    max_depth=10,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    classifier.fit(X_train, y_clf_train)
    y_clf_pred = classifier.predict(X_test)

    clf_metrics = {
        "accuracy": float(accuracy_score(y_clf_test, y_clf_pred)),
        "precision": float(precision_score(y_clf_test, y_clf_pred, zero_division=0)),
        "recall": float(recall_score(y_clf_test, y_clf_pred, zero_division=0)),
        "f1": float(f1_score(y_clf_test, y_clf_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_clf_test, y_clf_pred),
    }

    # Feature importance from Random Forest (always available for interpretability)
    rf_pipe = trained_pipelines["Random Forest"]
    raw_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_
    importance_df = (
        pd.DataFrame(
            {
                "Feature": [format_feature_name(n) for n in raw_names],
                "Importance": importances,
            }
        )
        .sort_values("Importance", ascending=False)
        .head(12)
        .reset_index(drop=True)
    )

    # Save best model bundle locally (optional reusable artifact)
    try:
        joblib.dump(
            {"regressor": best_regressor, "classifier": classifier, "model_name": best_model_name},
            MODEL_CACHE_PATH,
        )
    except OSError:
        pass

    return {
        "pipelines": trained_pipelines,
        "metrics_df": metrics_df,
        "best_model_name": best_model_name,
        "best_regressor": best_regressor,
        "classifier": classifier,
        "clf_metrics": clf_metrics,
        "y_test": y_reg_test,
        "predictions": predictions,
        "importance_df": importance_df,
    }


# ---------------------------------------------------------------------------
# Page Views
# ---------------------------------------------------------------------------
def render_prediction_page(df: pd.DataFrame, bundle: Dict[str, object]) -> None:
    """Main page: Interactive single-student score prediction & recommendations."""
    best_model_name = str(bundle["best_model_name"])
    metrics_df: pd.DataFrame = bundle["metrics_df"]  # type: ignore[assignment]
    best_r2 = float(metrics_df.loc[0, "R2 Score"])
    best_mae = float(metrics_df.loc[0, "MAE"])

    st.markdown(
        """
        <div class="hero-card">
            <h1>🎓 Student Performance Prediction System</h1>
            <p>
                Predict final exam scores, letter grades, and pass probabilities using Scikit-learn
                regression & classification models trained on 1,000 student academic records.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top KPI strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Dataset Records", f"{len(df):,}", f"{len(FEATURE_COLUMNS)} input features")
    with k2:
        short_model = best_model_name.replace(" Regression", " Reg.")
        render_kpi_card("Best ML Model", short_model, f"R² Score: {best_r2:.3f}")
    with k3:
        render_kpi_card("Avg. Prediction Error", f"±{best_mae:.2f}", "Mean Absolute Error (marks)")
    with k4:
        pass_rate = (df["pass_status"] == "Pass").mean() * 100
        render_kpi_card("Dataset Pass Rate", f"{pass_rate:.1f}%", f"Pass threshold: {int(PASS_THRESHOLD)}/100")

    st.markdown("### 📝 Enter Student Academic Profile")

    left_col, right_col = st.columns([1.08, 1.0], gap="large")

    with left_col:
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                study_hours = st.slider(
                    "Study Hours per Day", min_value=0.5, max_value=10.0, value=5.5, step=0.5
                )
                attendance = st.slider(
                    "Attendance (%)", min_value=40.0, max_value=100.0, value=84.0, step=1.0
                )
                previous_score = st.slider(
                    "Previous Exam Score", min_value=20.0, max_value=100.0, value=72.0, step=1.0
                )
                assignment_pct = st.slider(
                    "Assignment Completion (%)", min_value=30.0, max_value=100.0, value=82.0, step=1.0
                )
                practice_papers = st.slider(
                    "Practice Papers Solved", min_value=0, max_value=20, value=9, step=1
                )

            with c2:
                sleep_hours = st.slider(
                    "Sleep Hours per Night", min_value=4.0, max_value=9.5, value=7.2, step=0.1
                )
                gender = st.selectbox("Gender", options=["Female", "Male"], index=0)
                parent_education = st.selectbox(
                    "Parent Education Level",
                    options=["High School", "Bachelor's", "Master's", "PhD"],
                    index=1,
                )
                tutoring = st.radio("Extra Tutoring / Coaching", ["Yes", "No"], index=0, horizontal=True)
                internet_access = st.radio("Home Internet Access", ["Yes", "No"], index=0, horizontal=True)
                extracurricular = st.radio("Extracurricular Activities", ["Yes", "No"], index=0, horizontal=True)

            submitted = st.form_submit_button("🔮 Predict Final Score", type="primary", use_container_width=True)

    # Always compute live prediction for the current values so the right panel is populated on first load
    input_data = {
        "study_hours_per_day": study_hours,
        "attendance_pct": attendance,
        "previous_score": previous_score,
        "assignment_completion_pct": assignment_pct,
        "practice_papers_solved": practice_papers,
        "sleep_hours": sleep_hours,
        "gender": gender,
        "tutoring": tutoring,
        "internet_access": internet_access,
        "extracurricular": extracurricular,
        "parent_education": parent_education,
    }
    input_df = pd.DataFrame([input_data])

    regressor: Pipeline = bundle["best_regressor"]  # type: ignore[assignment]
    classifier: Pipeline = bundle["classifier"]  # type: ignore[assignment]

    predicted_score = float(np.clip(regressor.predict(input_df)[0], 0.0, 100.0))
    pass_proba = float(classifier.predict_proba(input_df)[0][1]) * 100.0
    grade = score_to_grade(predicted_score)
    is_pass = predicted_score >= PASS_THRESHOLD

    if submitted:
        st.toast(f"Prediction updated: {predicted_score:.1f} / 100 (Grade {grade})", icon="🎯")

    with right_col:
        banner_bg = "#ecfdf5" if is_pass else "#fef2f2"
        banner_border = "#10b981" if is_pass else "#ef4444"
        status_text = "LIKELY TO PASS" if is_pass else "AT RISK — NEEDS SUPPORT"
        status_color = "#047857" if is_pass else "#b91c1c"

        st.markdown(
            f"""
            <div class="result-banner" style="background:{banner_bg}; border-color:{banner_border};">
                <div style="font-size:0.78rem; font-weight:700; color:{status_color}; letter-spacing:0.06em;">
                    {status_text}
                </div>
                <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:0.35rem;">
                    <span style="font-size:2.3rem; font-weight:800; color:#0f172a;">
                        {predicted_score:.1f} <span style="font-size:1.1rem; color:#64748b;">/ 100</span>
                    </span>
                    <span style="font-size:1.55rem; font-weight:800; color:#3730a3;
                                 background:#e0e7ff; padding:0.15rem 0.75rem; border-radius:999px;">
                        Grade {grade}
                    </span>
                </div>
                <div style="font-size:0.9rem; color:#334155; margin-top:0.35rem;">
                    Pass Probability (Classifier): <strong>{pass_proba:.1f}%</strong> &nbsp;|&nbsp;
                    Class Average: <strong>{df['final_score'].mean():.1f}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Plotly gauge chart
        gauge_fig = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=round(predicted_score, 1),
                delta={
                    "reference": round(float(df["final_score"].mean()), 1),
                    "increasing": {"color": "#10b981"},
                    "decreasing": {"color": "#ef4444"},
                },
                number={"suffix": " / 100", "font": {"size": 26}},
                title={"text": "Predicted Score vs Class Average", "font": {"size": 14}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#4f46e5"},
                    "steps": [
                        {"range": [0, 45], "color": "#fee2e2"},
                        {"range": [45, 65], "color": "#fef3c7"},
                        {"range": [65, 85], "color": "#dbeafe"},
                        {"range": [85, 100], "color": "#d1fae5"},
                    ],
                    "threshold": {
                        "line": {"color": "#dc2626", "width": 3},
                        "thickness": 0.78,
                        "value": PASS_THRESHOLD,
                    },
                },
            )
        )
        gauge_fig.update_layout(height=255, margin=dict(l=30, r=38, t=42, b=10))
        st.plotly_chart(gauge_fig, width="stretch")

        st.markdown("#### 💡 Personalized Recommendations")
        for tip in generate_recommendations(input_data, predicted_score):
            st.markdown(f'<div class="tip-box">{tip}</div>', unsafe_allow_html=True)

    # What-if comparison mini chart
    st.markdown("---")
    st.markdown("#### 📈 Quick 'What-If' Sensitivity: Effect of Daily Study Hours")
    hours_grid = np.arange(1.0, 10.5, 0.5)
    what_if_rows = [{**input_data, "study_hours_per_day": float(h)} for h in hours_grid]
    what_if_preds = np.clip(regressor.predict(pd.DataFrame(what_if_rows)), 0.0, 100.0)
    what_if_df = pd.DataFrame({"Study Hours / Day": hours_grid, "Predicted Score": what_if_preds})

    wi_fig = px.line(
        what_if_df,
        x="Study Hours / Day",
        y="Predicted Score",
        markers=True,
        color_discrete_sequence=["#4f46e5"],
    )
    wi_fig.add_vline(
        x=study_hours,
        line_dash="dash",
        line_color="#10b981",
        annotation_text=f"Current: {study_hours:.1f} hrs",
    )
    wi_fig.add_hline(y=PASS_THRESHOLD, line_dash="dot", line_color="#ef4444", annotation_text="Pass Mark (45)")
    wi_fig.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=10), yaxis_range=[0, 102])
    st.plotly_chart(wi_fig, width="stretch")


def render_eda_page(df: pd.DataFrame) -> None:
    """Exploratory Data Analysis page using Plotly & Matplotlib."""
    st.markdown(
        """
        <div class="hero-card">
            <h1>📊 Exploratory Data Analysis (EDA)</h1>
            <p>Inspect distributions, grade breakdowns, correlations, and academic patterns across 1,000 students.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Mean Final Score", f"{df['final_score'].mean():.1f}", f"Std Dev: {df['final_score'].std():.1f}")
    with k2:
        render_kpi_card("Median Score", f"{df['final_score'].median():.1f}", f"Min: {df['final_score'].min():.1f} | Max: {df['final_score'].max():.1f}")
    with k3:
        render_kpi_card("Avg. Study Hours", f"{df['study_hours_per_day'].mean():.1f} hrs", "per day")
    with k4:
        render_kpi_card("Avg. Attendance", f"{df['attendance_pct'].mean():.1f}%", f"Missing values: {int(df.isna().sum().sum())}")

    st.markdown("")
    col1, col2 = st.columns(2)
    with col1:
        fig_hist = px.histogram(
            df,
            x="final_score",
            nbins=26,
            color="pass_status",
            color_discrete_map={"Pass": "#4f46e5", "Fail": "#ef4444"},
            title="Distribution of Final Exam Scores",
            labels={"final_score": "Final Score", "pass_status": "Status"},
        )
        fig_hist.update_layout(height=340, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_hist, width="stretch")

    with col2:
        grade_counts = df["grade"].value_counts().reindex(GRADE_ORDER, fill_value=0).reset_index()
        grade_counts.columns = ["Grade", "Students"]
        fig_grade = px.bar(
            grade_counts,
            x="Grade",
            y="Students",
            text="Students",
            color="Grade",
            color_discrete_sequence=["#059669", "#10b981", "#3b82f6", "#f59e0b", "#f97316", "#ef4444"],
            title="Letter Grade Distribution",
        )
        fig_grade.update_traces(textposition="outside")
        fig_grade.update_layout(height=340, showlegend=False, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_grade, width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        x_axis = st.selectbox(
            "Explore Feature vs Final Score:",
            options=NUMERIC_FEATURES,
            format_func=lambda k: FEATURE_LABELS.get(k, k),
            index=0,
        )
        fig_scatter = px.scatter(
            df,
            x=x_axis,
            y="final_score",
            color="tutoring",
            opacity=0.65,
            color_discrete_map={"Yes": "#4f46e5", "No": "#0ea5e9"},
            title=f"{FEATURE_LABELS[x_axis]} vs Final Score",
            labels={x_axis: FEATURE_LABELS[x_axis], "final_score": "Final Score", "tutoring": "Tutoring"},
        )
        fig_scatter.update_layout(height=340, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_scatter, width="stretch")

    with col4:
        st.markdown("##### Correlation Heatmap (Matplotlib)")
        corr_cols = NUMERIC_FEATURES + ["final_score"]
        corr = df[corr_cols].corr()
        short_labels = [
            "Study Hrs",
            "Attendance",
            "Prev Score",
            "Assignments",
            "Papers",
            "Sleep",
            "Final Score",
        ]
        fig_hm, ax = plt.subplots(figsize=(6.0, 4.4))
        im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(short_labels)))
        ax.set_yticks(range(len(short_labels)))
        ax.set_xticklabels(short_labels, rotation=32, ha="right", fontsize=8.5)
        ax.set_yticklabels(short_labels, fontsize=8.5)
        for i in range(len(short_labels)):
            for j in range(len(short_labels)):
                val = corr.iat[i, j]
                text_color = "white" if abs(val) > 0.55 else "#0f172a"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=7.5, fontweight="bold")
        fig_hm.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig_hm.tight_layout()
        st.pyplot(fig_hm, width="stretch")
        plt.close(fig_hm)

    st.markdown("#### 🗂️ Dataset Preview")
    st.dataframe(df.head(15), width="stretch", hide_index=True)


def render_model_page(bundle: Dict[str, object]) -> None:
    """Model comparison, evaluation metrics, residuals, feature importance, confusion matrix."""
    metrics_df: pd.DataFrame = bundle["metrics_df"]  # type: ignore[assignment]
    best_model_name = str(bundle["best_model_name"])
    y_test: np.ndarray = bundle["y_test"]  # type: ignore[assignment]
    predictions: Dict[str, np.ndarray] = bundle["predictions"]  # type: ignore[assignment]
    importance_df: pd.DataFrame = bundle["importance_df"]  # type: ignore[assignment]
    clf_metrics: Dict[str, object] = bundle["clf_metrics"]  # type: ignore[assignment]

    st.markdown(
        """
        <div class="hero-card">
            <h1>🧠 Model Evaluation & Comparison</h1>
            <p>Benchmarking 4 Scikit-learn regression models (80/20 split + 5-fold CV) and a Pass/Fail classifier.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(f"#### 🏆 Regression Benchmark (Selected Model: **{best_model_name}**)")
    st.dataframe(
        metrics_df.style.highlight_max(subset=["R2 Score", "5-Fold CV R2"], color="#dcfce7")
        .highlight_min(subset=["MAE", "RMSE"], color="#dbeafe")
        .format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "R2 Score": "{:.4f}", "5-Fold CV R2": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        y_pred_best = predictions[best_model_name]
        avp_df = pd.DataFrame({"Actual Score": y_test, "Predicted Score": y_pred_best})
        fig_avp = px.scatter(
            avp_df,
            x="Actual Score",
            y="Predicted Score",
            opacity=0.68,
            color_discrete_sequence=["#4f46e5"],
            title=f"Actual vs. Predicted Scores ({best_model_name})",
        )
        fig_avp.add_shape(
            type="line",
            x0=10,
            y0=10,
            x1=100,
            y1=100,
            line=dict(color="#ef4444", dash="dash", width=2),
        )
        fig_avp.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_avp, width="stretch")

    with col2:
        residuals = y_test - predictions[best_model_name]
        fig_res = px.histogram(
            pd.DataFrame({"Residual (Actual - Predicted)": residuals}),
            x="Residual (Actual - Predicted)",
            nbins=24,
            color_discrete_sequence=["#0ea5e9"],
            title="Residual Error Distribution",
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color="#ef4444")
        fig_res.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_res, width="stretch")

    col3, col4 = st.columns([1.2, 1.0])
    with col3:
        fig_imp = px.bar(
            importance_df.sort_values("Importance", ascending=True),
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=[[0.0, "#c7d2fe"], [0.5, "#6366f1"], [1.0, "#312e81"]],
            title="Top Feature Importances (Random Forest Regressor)",
        )
        fig_imp.update_layout(height=390, coloraxis_showscale=False, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_imp, width="stretch")

    with col4:
        st.markdown("#### ✅ Pass/Fail Classifier Metrics")
        cm_metrics = st.columns(2)
        with cm_metrics[0]:
            render_kpi_card("Accuracy", f"{clf_metrics['accuracy']*100:.1f}%", f"Precision: {clf_metrics['precision']*100:.1f}%")
        with cm_metrics[1]:
            render_kpi_card("F1 Score", f"{clf_metrics['f1']*100:.1f}%", f"Recall: {clf_metrics['recall']*100:.1f}%")

        st.markdown("")
        cm: np.ndarray = clf_metrics["confusion_matrix"]  # type: ignore[assignment]
        fig_cm, ax = plt.subplots(figsize=(4.6, 3.6))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Predicted Fail", "Predicted Pass"], fontsize=9)
        ax.set_yticklabels(["Actual Fail", "Actual Pass"], fontsize=9)
        ax.set_title("Confusion Matrix (Test Set, n=200)", fontsize=10.5, pad=10)
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "#0f172a"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=14, fontweight="bold")
        fig_cm.tight_layout()
        st.pyplot(fig_cm, width="stretch")
        plt.close(fig_cm)


def render_batch_page(df: pd.DataFrame, bundle: Dict[str, object]) -> None:
    """Batch prediction page for uploading a CSV of multiple students."""
    st.markdown(
        """
        <div class="hero-card">
            <h1>📁 Batch Student Prediction</h1>
            <p>Upload a CSV file containing multiple student records to predict scores, grades, and at-risk flags instantly.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_df = df[["student_id"] + FEATURE_COLUMNS].head(8)
    st.download_button(
        label="⬇️ Download Sample CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="sample_students_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload student CSV file", type=["csv"])
    batch_df = pd.read_csv(uploaded) if uploaded is not None else df[["student_id"] + FEATURE_COLUMNS].head(12).copy()

    if uploaded is None:
        st.info("Showing a live preview using 12 sample records from the dataset. Upload your own CSV above to score custom students.")

    missing_cols = [c for c in FEATURE_COLUMNS if c not in batch_df.columns]
    if missing_cols:
        st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}")
        return

    regressor: Pipeline = bundle["best_regressor"]  # type: ignore[assignment]
    classifier: Pipeline = bundle["classifier"]  # type: ignore[assignment]

    preds = np.clip(regressor.predict(batch_df[FEATURE_COLUMNS]), 0.0, 100.0).round(1)
    pass_probs = (classifier.predict_proba(batch_df[FEATURE_COLUMNS])[:, 1] * 100.0).round(1)

    results_df = batch_df.copy()
    results_df["predicted_score"] = preds
    results_df["predicted_grade"] = [score_to_grade(float(s)) for s in preds]
    results_df["pass_probability_pct"] = pass_probs
    results_df["risk_flag"] = np.where(preds >= PASS_THRESHOLD, "Safe (Pass)", "At Risk")

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Students Scored", f"{len(results_df)}", "batch total")
    with c2:
        render_kpi_card("Avg. Predicted Score", f"{results_df['predicted_score'].mean():.1f}", "out of 100")
    with c3:
        at_risk = int((results_df["risk_flag"] == "At Risk").sum())
        render_kpi_card("At-Risk Students", f"{at_risk}", f"below {int(PASS_THRESHOLD)} marks")

    st.markdown("#### 📋 Scored Results")
    st.dataframe(results_df, width="stretch", hide_index=True)

    st.download_button(
        label="⬇️ Download Predictions CSV",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="student_performance_predictions.csv",
        mime="text/csv",
        type="primary",
    )


# ---------------------------------------------------------------------------
# App Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_dataset()
    bundle = train_and_evaluate_models(df)

    page_options = {
        "predict": "🎯 Predict Performance",
        "eda": "📊 Data Analysis (EDA)",
        "models": "🧠 Model Comparison",
        "batch": "📁 Batch Prediction",
    }
    query_page = st.query_params.get("page", "predict")
    if isinstance(query_page, list):
        query_page = query_page[0]
    default_key = query_page if query_page in page_options else "predict"
    default_index = list(page_options.keys()).index(default_key)

    with st.sidebar:
        st.markdown("## 🎓 Navigation")
        selected_label = st.radio(
            "Go to",
            options=list(page_options.values()),
            index=default_index,
            label_visibility="collapsed",
        )
        selected_key = next(k for k, v in page_options.items() if v == selected_label)
        st.markdown("---")
        st.markdown(
            f"""
            <div class="sidebar-badge">
                <strong>Project Info</strong><br/>
                Topic: ML — Student Performance Prediction<br/>
                Records: <strong>{len(df):,}</strong> students<br/>
                Best Model: <strong>{bundle['best_model_name']}</strong><br/>
                Stack: Python, Pandas, NumPy, Scikit-learn, Plotly, Matplotlib, Streamlit<br/>
                Dev Tool: Google Antigravity
            </div>
            """,
            unsafe_allow_html=True,
        )

    if selected_key == "predict":
        render_prediction_page(df, bundle)
    elif selected_key == "eda":
        render_eda_page(df)
    elif selected_key == "models":
        render_model_page(bundle)
    elif selected_key == "batch":
        render_batch_page(df, bundle)


if __name__ == "__main__":
    main()
