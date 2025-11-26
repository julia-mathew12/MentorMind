import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from openai import OpenAI
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================================
# 🧠 CONFIGURATION
# ==========================================================
st.set_page_config(page_title="AI-Powered Student Performance Dashboard", layout="wide")

DATA_PATH = os.path.join(os.path.dirname(__file__), "cleaned_student_exam_scores.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../artifacts")


# ==========================================================
# 🤖 LOAD MODELS & DATA
# ==========================================================
@st.cache_resource
def load_models_and_data():
    try:
        regressor = joblib.load(os.path.join(MODEL_PATH, "best_regressor.pkl"))
        classifier = joblib.load(os.path.join(MODEL_PATH, "best_classifier.pkl"))
        df = pd.read_csv(DATA_PATH)
        return regressor, classifier, df
    except Exception as e:
        st.error(f"⚠️ Error loading models or dataset: {e}")
        return None, None, None


regressor, classifier, default_df = load_models_and_data()

if regressor is None or classifier is None:
    st.error("❌ Models or dataset not loaded properly.")
    st.stop()


# ==========================================================
# 🧩 FEATURE ALIGNMENT (Fix low score issue)
# ==========================================================
def align_features(input_df, model):
    if hasattr(model, "feature_names_in_"):
        model_features = list(model.feature_names_in_)
        aligned = pd.DataFrame(columns=model_features)

        for col in model_features:
            aligned[col] = input_df[col] if col in input_df.columns else default_df[col].mean()

        return aligned
    return input_df


# ==========================================================
# ⚡ AI SOCIATIC TUTOR USING OPENAI
# ==========================================================
def get_ai_feedback(prompt):
    try:
        client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a Socratic tutor helping students improve their learning strategies."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7
        )
        return response.choices[0].message.content

    except Exception as e:
        return f"⚠️ Unable to generate feedback. Error: {e}"


# ==========================================================
# 🖥️ MAIN UI
# ==========================================================
st.title("📘 AI-Powered Student Performance Dashboard")
st.markdown("Personalized learning insights and AI mentorship for students & teachers.")


# ----------------------------------------------------------
# 📌 SIDEBAR – Upload Dataset + Manual Input
# ----------------------------------------------------------
st.sidebar.header("📥 Dataset Upload & Manual Entry")

uploaded_file = st.sidebar.file_uploader("Upload New Dataset (CSV)", type=["csv"])

st.sidebar.markdown("### ✍️ Manual Student Entry")

hours_studied = st.sidebar.number_input("Hours Studied", 0.0, 24.0, 2.0)
attendance_percent = st.sidebar.slider("Attendance %", 0, 100, 85)
previous_scores = st.sidebar.number_input("Previous Score", 0.0, 100.0, 60.0)
sleep_hours = st.sidebar.slider("Sleep Hours", 0, 12, 7)

manual_df = pd.DataFrame({
    "hours_studied": [hours_studied],
    "attendance_percent": [attendance_percent],
    "previous_scores": [previous_scores],
    "sleep_hours": [sleep_hours],
})


# ==========================================================
# CASE 1: 📂 IF DATASET UPLOADED
# ==========================================================
if uploaded_file:

    dataset = pd.read_csv(uploaded_file)
    st.success("📂 New dataset uploaded successfully!")

    if "student_id" in dataset.columns:
        dataset["student_id"] = dataset["student_id"].astype("category").cat.codes

    st.subheader("📊 Dataset Overview")
    st.dataframe(dataset.head())

    st.markdown("### 🔍 Summary Statistics")
    st.write(dataset.describe())

    if "hours_studied" in dataset.columns and "exam_score" in dataset.columns:
        st.subheader("📈 Hours Studied vs Exam Score")
        st.scatter_chart(dataset, x="hours_studied", y="exam_score")

    if "attendance_percent" in dataset.columns and "exam_score" in dataset.columns:
        st.subheader("📊 Attendance vs Exam Score")
        st.scatter_chart(dataset, x="attendance_percent", y="exam_score")

    if "exam_score" in dataset.columns:
        st.subheader("📊 Score Distribution")
        st.bar_chart(dataset["exam_score"])

    st.sidebar.markdown("---")
    st.sidebar.subheader("Select Student From Uploaded Dataset")

    student_index = st.sidebar.number_input(
        "Choose row number",
        min_value=0,
        max_value=len(dataset) - 1,
        value=0
    )

    selected_student = dataset.iloc[[student_index]]

    if st.sidebar.button("🔮 Predict Selected Student"):
        aligned_reg = align_features(selected_student, regressor)
        aligned_clf = align_features(selected_student, classifier)

        predicted_score = regressor.predict(aligned_reg)[0]
        pass_prediction = classifier.predict(aligned_clf)[0]

        st.subheader("🎯 Prediction Results")
        st.metric("Predicted Score", f"{predicted_score:.2f} / 100")
        st.metric("Pass/Fail", "✅ Pass" if pass_prediction == 1 else "❌ Fail")

        feedback_prompt = (
            f"A student studies {hours_studied} hours/day, has {attendance_percent}% attendance, "
            f"sleeps {sleep_hours} hours daily, and scored around {predicted_score:.2f}. "
            f"1. Strengths\n"
            f"2. Areas to Improve\n"
            f"Give constructive feedback and personalized study tips to improve performance."
            f"Generate a personalized learning analysis with:\n"
            f"Motivational quote at the end.\n"
            f"Weekly Study Schedule"
        )

        ai_feedback = get_ai_feedback(feedback_prompt)

        st.subheader("🧠 AI Tutor Feedback")
        st.write(ai_feedback)


# ==========================================================
# MANUAL PREDICTION ALWAYS AVAILABLE
# ==========================================================
st.markdown("---")
st.subheader("🎯 Manual Prediction Results")

if st.sidebar.button("🔮 Predict Manual Entry"):

    aligned_reg = align_features(manual_df, regressor)
    aligned_clf = align_features(manual_df, classifier)

    predicted_score = regressor.predict(aligned_reg)[0]
    pass_prediction = classifier.predict(aligned_clf)[0]

    st.metric("Predicted Exam Score", f"{predicted_score:.2f} / 100")
    st.metric("Pass/Fail", "✅ Pass" if pass_prediction == 1 else "❌ Fail")

    prompt = (
        f"A student studies {hours_studied} hours/day, has {attendance_percent}% attendance, "
            f"sleeps {sleep_hours} hours daily, and scored around {predicted_score:.2f}. "
            f"1. Strengths\n"
            f"2. Areas to Improve\n"
            f"Give constructive feedback and personalized study tips to improve performance."
            f"Generate a personalized learning analysis with:\n"
            f"Motivational quote at the end.\n"
            f"Weekly Study Schedule"
    )

    st.subheader("🧠 AI Socratic Tutor Suggestions")
    st.write(get_ai_feedback(prompt))
