
import streamlit as st
import pandas as pd
import joblib, json, os
from io import StringIO

st.set_page_config(page_title="Student Dropout Risk Dashboard", layout="wide")

st.title("🎓 Student Dropout Risk Dashboard")

st.markdown("""Use this dashboard to identify at-risk students based on attendance, marks and activity.
- Train a model with `python src/train.py --data data/your_file.csv --target dropout`
- Then upload the same-format CSV here or score individual entries.
""")

# Load model
model_path = "models/model_best.pkl"
meta_path = "models/training_results.json"
model = None
meta = None

if os.path.exists(model_path):
    model = joblib.load(model_path)
if os.path.exists(meta_path):
    with open(meta_path) as f:
        meta = json.load(f)

col1, col2 = st.columns([2,1])

with col1:
    st.subheader("📤 Batch Scoring (Upload CSV)")
    uploaded = st.file_uploader("Upload CSV with the same columns as used for training (excluding target).", type=["csv"])
    if uploaded and model:
        df = pd.read_csv(uploaded)
        proba = model.predict_proba(df)[:,1]
        df_out = df.copy()
        df_out["dropout_risk"] = proba
        # Simple rule-based risk banding
        df_out["risk_band"] = pd.cut(df_out["dropout_risk"],
                                     bins=[-1, 0.33, 0.66, 1.01],
                                     labels=["Low", "Medium", "High"])
        st.dataframe(df_out.sort_values("dropout_risk", ascending=False))
        st.download_button("Download Scored CSV", df_out.to_csv(index=False), "scored_students.csv", "text/csv")

with col2:
    st.subheader("🧑‍🎓 Single Student Scoring")
    # Create inputs based on sample schema
    attendance_rate = st.slider("Attendance Rate (0-1)", 0.0, 1.0, 0.75, 0.01)
    avg_marks = st.slider("Average Marks (0-100)", 0, 100, 65, 1)
    extracurricular_count = st.number_input("Extracurricular Count", min_value=0, max_value=10, value=1, step=1)
    parent_meetings = st.number_input("Parent Meetings Attended", min_value=0, max_value=10, value=1, step=1)
    warnings_count = st.number_input("Warnings/Disciplinary Notes", min_value=0, max_value=10, value=0, step=1)
    previous_failures = st.number_input("Previous Failures", min_value=0, max_value=10, value=0, step=1)
    study_time_hours = st.slider("Daily Study Time (hrs)", 0.0, 8.0, 2.0, 0.25)
    participation_score = st.slider("Class Participation (0-1)", 0.0, 1.0, 0.6, 0.01)
    age = st.number_input("Age", min_value=15, max_value=40, value=19, step=1)
    gender = st.selectbox("Gender", ["M","F"])
    internet = st.selectbox("Internet Access", ["Yes","No"])
    address = st.selectbox("Address", ["Urban","Rural"])

    if st.button("Predict Risk"):
        row = pd.DataFrame([{
            "attendance_rate": attendance_rate,
            "avg_marks": avg_marks,
            "extracurricular_count": extracurricular_count,
            "parent_meetings": parent_meetings,
            "warnings_count": warnings_count,
            "previous_failures": previous_failures,
            "study_time_hours": study_time_hours,
            "participation_score": participation_score,
            "age": age,
            "gender": gender,
            "internet": internet,
            "address": address
        }])
        if model:
            prob = model.predict_proba(row)[0,1]
            band = "Low" if prob < 0.33 else ("Medium" if prob < 0.66 else "High")
            st.metric("Dropout Risk (0-1)", f"{prob:.2f}", help="Probability output from the classifier")
            st.success(f"Risk Band: {band}")
        else:
            st.warning("Model not found. Train first via `src/train.py`.")

st.caption("Tip: Update feature list and UI controls to match your Kaggle dataset columns.")