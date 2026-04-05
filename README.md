# Student Dropout Prediction (Minor Project)

This repository contains a complete minor project for B.Tech (CSE) III year.

## Objective
Predict students at risk of dropping out based on attendance, marks, and activity.

## Dataset
- Default: a **synthetic sample** dataset is provided at `data/students_sample.csv` so everything runs out-of-the-box.
- Replace with Kaggle *Student Performance* dataset of your choice. Common options:
  - "Students Performance in Exams"
  - "Student Performance Factors"
  - "Predict Students Dropout and Academic Success"
After downloading from Kaggle, place your CSV in `data/` and update the `--data` path while training.

## Tech Stack
- Python, scikit-learn, XGBoost, Streamlit

## Quickstart

### 1) Create a virtual environment and install dependencies
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Train models
```bash
python src/train.py --data data/students_sample.csv --target dropout --model_dir models
```

### 3) Launch dashboard
```bash
streamlit run src/app_streamlit.py
```
Open the URL shown in the terminal.

## Files
- `src/train.py` — training & evaluation; saves `models/model_xgb.pkl`, `models/preprocessor.pkl`
- `src/app_streamlit.py` — Streamlit faculty dashboard for risk scoring
- `src/utils.py` — shared helpers (loading, preprocessing)
- `reports/Minor_Project_Report.pdf` — complete project documentation
- `reports/Minor_Project_Slides.pptx` — PPT presentation
- `data/students_sample.csv` — synthetic dataset for demo

## Notes
- If XGBoost is unavailable on your machine, the script auto-falls back to Logistic Regression.
- For Kaggle datasets with different column names, update the column mapping portion inside `src/train.py` or pass a schema JSON via `--schema` (see code for details).
