"""
Trains the Logistic Regression lung cancer risk model and saves it as
lung_cancer_model.pkl + lung_cancer_scaler.pkl for the Streamlit app to use.

Run this once locally:  python3 train_model.py
(Replace generate_synthetic_data() with pd.read_csv("your_real_data.csv")
 to train on a real dataset instead of synthetic demo data.)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

FEATURE_COLUMNS = [
    "AGE", "GENDER", "AREA_TYPE", "FAMILY_HISTORY", "SMOKING",
    "ALCOHOL_CONSUMING", "CHRONIC_DISEASE", "FATIGUE", "ALLERGY",
    "WHEEZING", "COUGHING", "SHORTNESS_OF_BREATH", "CHEST_PAIN",
    "AIR_POLLUTION_EXPOSURE",
]
TARGET_COLUMN = "LUNG_CANCER"


def generate_synthetic_data(n_samples: int = 1200) -> pd.DataFrame:
    data = {
        "AGE": np.random.randint(20, 85, n_samples),
        "GENDER": np.random.randint(0, 2, n_samples),
        "AREA_TYPE": np.random.randint(0, 2, n_samples),
        "FAMILY_HISTORY": np.random.binomial(1, 0.25, n_samples),
        "SMOKING": np.random.binomial(1, 0.35, n_samples),
        "ALCOHOL_CONSUMING": np.random.binomial(1, 0.30, n_samples),
        "CHRONIC_DISEASE": np.random.binomial(1, 0.20, n_samples),
        "FATIGUE": np.random.binomial(1, 0.40, n_samples),
        "ALLERGY": np.random.binomial(1, 0.25, n_samples),
        "WHEEZING": np.random.binomial(1, 0.30, n_samples),
        "COUGHING": np.random.binomial(1, 0.45, n_samples),
        "SHORTNESS_OF_BREATH": np.random.binomial(1, 0.35, n_samples),
        "CHEST_PAIN": np.random.binomial(1, 0.30, n_samples),
        "AIR_POLLUTION_EXPOSURE": np.random.binomial(1, 0.40, n_samples),
    }
    df = pd.DataFrame(data)
    risk_score = (
        0.035 * (df["AGE"] - 20)
        + 1.4 * df["SMOKING"]
        + 1.1 * df["FAMILY_HISTORY"]
        + 0.6 * df["CHRONIC_DISEASE"]
        + 0.5 * df["AIR_POLLUTION_EXPOSURE"]
        + 0.4 * df["COUGHING"]
        + 0.4 * df["SHORTNESS_OF_BREATH"]
        + 0.35 * df["CHEST_PAIN"]
        + 0.3 * df["WHEEZING"]
        + 0.2 * df["FATIGUE"]
        + 0.15 * df["ALCOHOL_CONSUMING"]
        + 0.1 * df["ALLERGY"]
        + 0.2 * df["GENDER"]
        + 0.1 * (1 - df["AREA_TYPE"])
        - 3.2
    )
    prob = 1 / (1 + np.exp(-risk_score))
    df[TARGET_COLUMN] = np.random.binomial(1, prob)
    return df


def main():
    # ---- Swap this line for pd.read_csv("your_real_data.csv") when you
    # ---- have real patient data with the same column names.
    df = generate_synthetic_data(n_samples=1200)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=["No Cancer", "Cancer"]))

    joblib.dump(model, "lung_cancer_model.pkl")
    joblib.dump(scaler, "lung_cancer_scaler.pkl")
    print("Saved lung_cancer_model.pkl and lung_cancer_scaler.pkl")


if __name__ == "__main__":
    main()
