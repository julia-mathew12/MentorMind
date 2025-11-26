# day5_tuning.py
# 🎯 Day 5: Model Tuning and Best Model Selection

import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from xgboost import XGBRegressor, XGBClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings("ignore")

# ---------- Configuration ----------
def ensureFolders():
    os.makedirs("../artifacts", exist_ok=True)
    os.makedirs("../plots", exist_ok=True)

dataPath = "cleaned_student_exam_scores.csv"
passThreshold = 35.0

# ---------- Load Dataset ----------
def loadDataset(path):
    print("📘 Loading dataset:", path)
    return pd.read_csv(path)

# ---------- Prepare Features ----------
def prepareData(df):
    X = df.drop(columns=["student_id", "exam_score"])
    y_reg = df["exam_score"]
    y_clf = (y_reg >= passThreshold).astype(int)
    return X, y_reg, y_clf

# ---------- Main ----------
def main():
    ensureFolders()
    df = loadDataset(dataPath)
    X, y_reg, y_clf = prepareData(df)
    X_train, X_test, yreg_train, yreg_test, yclf_train, yclf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )

    print("🔧 Starting hyperparameter tuning...")

    # --- Regression: Random Forest & XGBoost ---
    regressors = {
        "RandomForestRegressor": (RandomForestRegressor(random_state=42),
                                  {"n_estimators": [100, 200],
                                   "max_depth": [None, 10, 20],
                                   "min_samples_split": [2, 5]}),
        "XGBRegressor": (XGBRegressor(random_state=42, n_estimators=100, learning_rate=0.1),
                         {"max_depth": [3, 5, 7],
                          "learning_rate": [0.05, 0.1, 0.2],
                          "n_estimators": [100, 200]})
    }

    bestRegModel = None
    bestRegScore = float("inf")
    bestRegName = None

    for name, (model, params) in regressors.items():
        print(f"🔍 Tuning {name}...")
        grid = GridSearchCV(model, params, cv=3, scoring="neg_mean_squared_error", n_jobs=-1)
        grid.fit(X_train, yreg_train)
        preds = grid.best_estimator_.predict(X_test)
        mse = mean_squared_error(yreg_test, preds)
        if mse < bestRegScore:
            bestRegScore = mse
            bestRegModel = grid.best_estimator_
            bestRegName = name
        print(f"✅ Best params for {name}: {grid.best_params_}")

    # --- Classification: Random Forest & XGBoost ---
    classifiers = {
        "RandomForestClassifier": (RandomForestClassifier(random_state=42),
                                   {"n_estimators": [100, 200],
                                    "max_depth": [None, 10, 20],
                                    "min_samples_split": [2, 5]}),
        "XGBClassifier": (XGBClassifier(random_state=42, n_estimators=100, learning_rate=0.1),
                          {"max_depth": [3, 5, 7],
                           "learning_rate": [0.05, 0.1, 0.2],
                           "n_estimators": [100, 200]})
    }

    bestClfModel = None
    bestClfScore = 0
    bestClfName = None

    for name, (model, params) in classifiers.items():
        print(f"🔍 Tuning {name}...")
        grid = GridSearchCV(model, params, cv=3, scoring="accuracy", n_jobs=-1)
        grid.fit(X_train, yclf_train)
        preds = grid.best_estimator_.predict(X_test)
        acc = accuracy_score(yclf_test, preds)
        if acc > bestClfScore:
            bestClfScore = acc
            bestClfModel = grid.best_estimator_
            bestClfName = name
        print(f"✅ Best params for {name}: {grid.best_params_}")

    # --- Save Tuned Models ---
    joblib.dump(bestRegModel, "../artifacts/tuned_best_regressor.pkl")
    joblib.dump(bestClfModel, "../artifacts/tuned_best_classifier.pkl")

    report = {
        "best_regressor": bestRegName,
        "best_classifier": bestClfName,
        "best_regressor_mse": bestRegScore,
        "best_classifier_accuracy": bestClfScore
    }

    with open("../artifacts/tuning_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n✅ Tuning Complete!")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
