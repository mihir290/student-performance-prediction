# Student Performance Prediction System

An end-to-end **Machine Learning web application** built with **Python, Pandas, NumPy, Scikit-learn, Matplotlib, Plotly, and Streamlit** that predicts a student's final exam score (0–100), letter grade, and pass/at-risk probability based on academic habits and learning resources.

> Developed using **Google Antigravity** following the *AI Project Submission Guidelines*.

---

## Mandatory Submission Files

| # | File | Description |
|---|------|-------------|
| 1 | `app.py` | Complete Python source code (ML pipeline + interactive Streamlit UI) |
| 2 | `student_performance_dataset.csv` | Dataset of 1,000 student records across 15 columns |
| 3 | `requirements.txt` | All required Python libraries |
| 4 | `Project_Report.pdf` | Project overview, methodology, model results, and UI/output screenshots |

Additional repository files:
- `screenshots/` — Captured screenshots of the running Streamlit application
- `README.md` — Documentation and setup instructions
- `.gitignore` — Clean Git ignore rules

---

## Key Features

- **Interactive Score Prediction** — Adjust sliders for study hours, attendance, previous exam score, assignment completion, practice papers, sleep hours, and learning resources to receive an instant predicted score, grade (`A+` to `F`), pass probability, Plotly gauge chart, and personalized study recommendations.
- **"What-If" Sensitivity Analysis** — Real-time curve showing how changing daily study hours affects the projected final score.
- **Exploratory Data Analysis (EDA)** — Interactive Plotly histograms, grade bar charts, feature-vs-score scatter plots, and a Matplotlib correlation heatmap.
- **Model Comparison & Evaluation** — Benchmarks four Scikit-learn regressors (`Linear Regression`, `Ridge Regression`, `Random Forest`, `Gradient Boosting`) using an 80/20 stratified train-test split and 5-fold cross-validation, plus a `Random Forest Classifier` for Pass/Fail prediction with confusion matrix and F1 score.
- **Batch CSV Prediction** — Upload a CSV of multiple students (or download the sample template), generate predictions for the whole class, inspect at-risk flags, and export scored results.

---

## Model Performance Summary

Test set evaluation (`n = 200`, 80/20 stratified split):

| Model | MAE | RMSE | R² Score | 5-Fold CV R² |
|-------|-----|------|----------|--------------|
| **Linear Regression** *(Selected)* | **4.06** | **5.02** | **0.9175** | **0.8913** |
| Ridge Regression | 4.06 | 5.02 | 0.9175 | 0.8913 |
| Gradient Boosting | 4.53 | 5.59 | 0.8977 | 0.8901 |
| Random Forest | 4.66 | 5.82 | 0.8890 | 0.8731 |

**Pass/Fail Classifier (`RandomForestClassifier`, balanced weights):**
- **Accuracy:** 93.5% | **Precision:** 96.2% | **Recall:** 96.7% | **F1 Score:** 96.4%

---

## Dataset Overview

`student_performance_dataset.csv` is a synthetic educational benchmark dataset containing **1,000 student records** (no missing values) with realistic academic correlations:

- **Input Features (11):** `gender`, `study_hours_per_day`, `attendance_pct`, `previous_score`, `assignment_completion_pct`, `practice_papers_solved`, `sleep_hours`, `tutoring`, `internet_access`, `extracurricular`, `parent_education`
- **Target Variables:** `final_score` (0–100, mean 69.45, std 17.21), `pass_status` (`Pass` if ≥ 45: 906 Pass / 94 Fail), and `grade` (`A+`, `A`, `B`, `C`, `D`, `F`)

---

## How to Run Locally

```bash
# 1. Clone the repository
git clone <your-public-repo-url>
cd student-performance-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit web app
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## Screenshots

### Prediction Dashboard & Output
![Prediction UI](screenshots/01_predict_ui.png)

### Exploratory Data Analysis (EDA)
![EDA Charts](screenshots/02_eda_charts.png)

### Model Evaluation & Comparison
![Model Comparison](screenshots/03_model_comparison.png)

### Correlation Heatmap & Pass/Fail Confusion Matrix
![Correlation Heatmap](screenshots/04_correlation_heatmap.png)
![Confusion Matrix](screenshots/05_confusion_matrix.png)

### Feature Importance & What-If Study Hours Curve
![Feature Importance](screenshots/06_feature_importance.png)
![What-If Sensitivity](screenshots/07_what_if_study_hours.png)
