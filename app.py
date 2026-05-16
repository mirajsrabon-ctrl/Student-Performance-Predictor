import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from train_model import train_and_save

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# ── Load or train model ───────────────────────────────────────────────────────
MODEL_PATH = "model.pkl"
if not os.path.exists(MODEL_PATH):
    st.info("Training model for the first time — takes a few seconds...")
    train_and_save(MODEL_PATH)

model, scaler, feature_names = joblib.load(MODEL_PATH)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🎓 Student Performance Predictor")
st.markdown(
    "Enter your study habits and background details below. "
    "The AI model will predict whether you are likely to **pass or fail** "
    "and show you which factors matter most."
)
st.divider()

# ── Input form ────────────────────────────────────────────────────────────────
st.subheader("📚 Academic Inputs")
col1, col2 = st.columns(2)

with col1:
    study_time = st.slider("Weekly study hours", 0, 40, 10,
                           help="How many hours per week do you study?")
    absences = st.slider("Number of absences (per year)", 0, 93, 5,
                         help="How many classes have you missed?")
    failures = st.slider("Past subject failures", 0, 4, 0,
                         help="How many subjects have you failed before?")

with col2:
    G1 = st.slider("Grade Period 1 (0–20)", 0, 20, 10,
                   help="Your first period exam grade")
    G2 = st.slider("Grade Period 2 (0–20)", 0, 20, 10,
                   help="Your second period exam grade")
    higher = st.selectbox("Want to pursue higher education?", ["Yes", "No"])

st.subheader("🏠 Lifestyle & Support")
col3, col4 = st.columns(2)

with col3:
    internet = st.selectbox("Internet access at home?", ["Yes", "No"])
    schoolsup = st.selectbox("Extra school support?", ["No", "Yes"])
    famsup = st.selectbox("Family educational support?", ["Yes", "No"])

with col4:
    freetime = st.slider("Free time after school (1=low, 5=high)", 1, 5, 3)
    goout = st.slider("Going out with friends (1=low, 5=high)", 1, 5, 2)
    health = st.slider("Current health status (1=bad, 5=great)", 1, 5, 3)

st.subheader("👨‍👩‍👧 Family Background")
col5, col6 = st.columns(2)

with col5:
    Medu = st.slider("Mother's education (0=none, 4=university)", 0, 4, 2)
    Fedu = st.slider("Father's education (0=none, 4=university)", 0, 4, 2)

with col6:
    famrel = st.slider("Family relationship quality (1=bad, 5=great)", 1, 5, 4)
    Dalc = st.slider("Weekday alcohol use (1=low, 5=high)", 1, 5, 1)

st.divider()

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("🔮 Predict My Performance", use_container_width=True, type="primary"):

    # Build input in the same order as training features
    input_dict = {
        "studytime":   study_time,
        "absences":    absences,
        "failures":    failures,
        "G1":          G1,
        "G2":          G2,
        "higher":      1 if higher == "Yes" else 0,
        "internet":    1 if internet == "Yes" else 0,
        "schoolsup":   1 if schoolsup == "Yes" else 0,
        "famsup":      1 if famsup == "Yes" else 0,
        "freetime":    freetime,
        "goout":       goout,
        "health":      health,
        "Medu":        Medu,
        "Fedu":        Fedu,
        "famrel":      famrel,
        "Dalc":        Dalc,
    }

    X = pd.DataFrame([input_dict])[feature_names]
    X_scaled = scaler.transform(X)

    pred = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0]
    pass_prob = round(proba[1] * 100, 1)
    fail_prob = round(proba[0] * 100, 1)
    confidence = max(pass_prob, fail_prob)

    # ── Result display ────────────────────────────────────────────────────────
    st.subheader("📊 Prediction Result")

    if pred == 1:
        st.success(f"✅ **Likely to PASS** — Model confidence: {confidence:.0f}%")
    else:
        st.error(f"⚠️ **At Risk of FAILING** — Model confidence: {confidence:.0f}%")

    col_a, col_b = st.columns(2)
    col_a.metric("Pass Probability", f"{pass_prob}%")
    col_b.metric("Fail Probability", f"{fail_prob}%")

    st.progress(int(pass_prob) / 100, text=f"Pass probability: {pass_prob}%")

    # ── Feature importance ────────────────────────────────────────────────────
    st.subheader("🔍 What Influenced This Prediction?")
    coef = model.coef_[0]
    importance = pd.DataFrame({
        "Feature": feature_names,
        "Impact": coef * X_scaled[0]
    }).sort_values("Impact", ascending=False)

    importance["Direction"] = importance["Impact"].apply(
        lambda x: "✅ Positive" if x > 0 else "⚠️ Negative"
    )
    importance["Impact (abs)"] = importance["Impact"].abs().round(3)
    top = importance.head(8)[["Feature", "Direction", "Impact (abs)"]]
    st.dataframe(top, use_container_width=True, hide_index=True)

    # ── Personalised tips ─────────────────────────────────────────────────────
    st.subheader("💡 Personalised Improvement Tips")
    tips = []
    if study_time < 10:
        tips.append("📖 Increase your weekly study hours — aim for at least 15h/week.")
    if absences > 10:
        tips.append("🏫 Reduce absences — attendance is one of the strongest predictors of passing.")
    if failures > 0:
        tips.append("🆘 Consider tutoring for subjects you've failed before.")
    if G1 < 10 or G2 < 10:
        tips.append("📝 Your period grades are low — focus on improving exam technique.")
    if goout >= 4:
        tips.append("🎮 High social activity may be cutting into study time.")
    if Dalc >= 3:
        tips.append("🚫 Reducing weekday alcohol use is strongly linked to better outcomes.")
    if not tips:
        tips.append("🌟 Your profile looks strong! Keep up your current habits.")

    for tip in tips:
        st.info(tip)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Model: Logistic Regression · Dataset: UCI Student Performance · "
    "Built by Miraj Srabon · [GitHub](https://github.com) · "
    "Project for AI/Data Science portfolio"
)
