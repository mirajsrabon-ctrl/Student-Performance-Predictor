"""
train_model.py
──────────────
Downloads the UCI Student Performance dataset, trains a Logistic Regression
model, and saves it to disk using joblib.

Run this once:  python train_model.py
Or it is called automatically by app.py on first launch.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import urllib.request
import zipfile
import os

# ── Feature columns we use (subset of the full dataset) ──────────────────────
FEATURES = [
    "studytime", "absences", "failures", "G1", "G2",
    "higher", "internet", "schoolsup", "famsup",
    "freetime", "goout", "health", "Medu", "Fedu", "famrel", "Dalc",
]

TARGET = "pass"   # 1 = final grade G3 >= 10, 0 = fail


def download_dataset():
    """Download UCI dataset from the archive if not already present."""
    url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/"
        "00320/student.zip"
    )
    if not os.path.exists("student-mat.csv"):
        print("Downloading UCI Student Performance dataset...")
        urllib.request.urlretrieve(url, "student.zip")
        with zipfile.ZipFile("student.zip", "r") as z:
            z.extractall(".")
        os.remove("student.zip")
        print("Download complete.")
    else:
        print("Dataset already present.")


def load_data():
    """Load and preprocess the student math dataset."""
    download_dataset()
    df = pd.read_csv("student-mat.csv", sep=";")

    # Binary target: pass if final grade >= 10
    df[TARGET] = (df["G3"] >= 10).astype(int)

    # Encode binary columns
    binary_cols = {
        "higher":    {"yes": 1, "no": 0},
        "internet":  {"yes": 1, "no": 0},
        "schoolsup": {"yes": 1, "no": 0},
        "famsup":    {"yes": 1, "no": 0},
    }
    for col, mapping in binary_cols.items():
        df[col] = df[col].map(mapping)

    X = df[FEATURES]
    y = df[TARGET]
    return X, y


def train_and_save(model_path="model.pkl"):
    """Train the model and save to disk. Returns (model, scaler, features)."""
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nModel trained successfully!")
    print(f"Test accuracy: {acc:.2%}")
    print("\nDetailed report:")
    print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))

    joblib.dump((model, scaler, list(X.columns)), model_path)
    print(f"Model saved to '{model_path}'")
    return model, scaler, list(X.columns)


if __name__ == "__main__":
    train_and_save()
