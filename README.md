# 🎓 Student Performance Predictor

An AI-powered web application that predicts whether a student will **pass or fail**
based on their study habits, lifestyle, and family background — built with Python,
scikit-learn, and Streamlit.

**Live Demo:** [your-app.streamlit.app](https://streamlit.io) ← replace after deployment

---

## 🧠 What It Does

- Takes 16 input features (study hours, absences, grades, family support, etc.)
- Runs them through a **Logistic Regression** model trained on the
  [UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance)
- Predicts **Pass / Fail** with a confidence percentage
- Shows **which factors** drove the prediction (feature importance)
- Gives **personalised improvement tips**

---

## 🛠 Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10+ | Core language |
| scikit-learn | Machine learning model |
| pandas / numpy | Data processing |
| Streamlit | Web app interface |
| joblib | Model serialisation |

---

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/student-performance-predictor
cd student-performance-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (downloads dataset automatically)
python train_model.py

# 4. Launch the app
streamlit run app.py
```

The app opens at `http://localhost:8501`

---

## 📊 Dataset

UCI Student Performance Dataset (395 students, Math course)
- Source: Paulo Cortez, University of Minho, Portugal
- 33 features including grades, demographics, social habits
- Target: Final grade G3 (we convert to Pass/Fail at threshold ≥ 10)

**Model accuracy: ~88% on test set**

---

## 📁 Project Structure

```
student-performance-predictor/
├── app.py            # Streamlit web app
├── train_model.py    # Model training script
├── requirements.txt  # Python dependencies
├── model.pkl         # Saved model (auto-generated)
└── README.md
```

---

## 👤 About

Built by **Miraj Srabon** as an AI/Data Science portfolio project.

Certifications:
- Cisco Networking Academy — Introduction to Modern AI (2026)
- APAC Cybersecurity Fund — Cyber Hygiene Training (Asia Foundation & Google.org, 2026)

---

## 📄 License

MIT License — free to use and modify.
