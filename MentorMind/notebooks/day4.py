# day4_training.py (FINAL VERSION)
# Builds, evaluates, and saves regression & classification models for student performance prediction.

import os
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix)

from xgboost import XGBRegressor, XGBClassifier

# ---------- Configuration ----------
def ensure_folders():
    os.makedirs("../artifacts", exist_ok=True)
    os.makedirs("../plots", exist_ok=True)

data_path = "cleaned_student_exam_scores.csv"  # Must be in same folder as this script
pass_threshold = 35.0

# ---------- Utilities ----------
def load_dataset(path):
    print("Loading dataset:", path)
    df = pd.read_csv(path)
    print(f"✅ Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
    return df

def prepare_features_and_targets(df):
    features = [c for c in df.columns if c not in ("student_id", "exam_score")]
    X = df[features].copy()
    y_reg = df["exam_score"].copy()
    y_clf = (y_reg >= pass_threshold).astype(int)
    return X, y_reg, y_clf, features

def encode_categorical_if_any(X_train, X_test, X_all=None):
    categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    if not categorical_cols:
        return X_train, X_test
    if X_all is None:
        X_all = pd.concat([X_train, X_test], axis=0)
    X_dum = pd.get_dummies(X_all, drop_first=True)
    X_train_d = X_dum.iloc[:len(X_train), :].reset_index(drop=True)
    X_test_d = X_dum.iloc[len(X_train):, :].reset_index(drop=True)
    X_train_d, X_test_d = X_train_d.align(X_test_d, join='left', axis=1, fill_value=0)
    return X_train_d, X_test_d

# ---------- Training & Evaluation ----------
def train_and_evaluate_regression(X_train, X_test, y_train, y_test):
    regressors = {
        "LinearRegression": LinearRegression(),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=42),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=100, random_state=42),
        "KNNRegressor": KNeighborsRegressor(n_neighbors=5),
        "XGBRegressor": XGBRegressor(random_state=42, n_estimators=100, learning_rate=0.1)
    }

    regression_results = {}
    for name, model in regressors.items():
        print("Training regressor:", name)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        rmse = mse ** 0.5
        r2 = r2_score(y_test, preds)
        regression_results[name] = {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2)}
        joblib.dump(model, f"../artifacts/{name}.pkl")
    return regression_results

def train_and_evaluate_classification(X_train, X_test, y_train, y_test):
    classifiers = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "DecisionTreeClassifier": DecisionTreeClassifier(random_state=42),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNNClassifier": KNeighborsClassifier(n_neighbors=5),
        "XGBClassifier": XGBClassifier(random_state=42, n_estimators=100, learning_rate=0.1)
    }

    classification_results = {}
    for name, clf in classifiers.items():
        print("Training classifier:", name)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        classification_results[name] = {
            "Accuracy": float(acc), "Precision": float(prec),
            "Recall": float(rec), "F1": float(f1)
        }
        joblib.dump(clf, f"../artifacts/{name}.pkl")
    return classification_results

# ---------- Plotting ----------
def plot_actual_vs_predicted(y_test, y_pred, out_path):
    plt.figure(figsize=(6,6))
    sns.scatterplot(x=y_test, y=y_pred)
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'r--')
    plt.xlabel("Actual Exam Score")
    plt.ylabel("Predicted Exam Score")
    plt.title("Actual vs Predicted Exam Score")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_feature_importances(model, feature_names, out_path):
    if hasattr(model, "feature_importances_"):
        fi = model.feature_importances_
        fi_df = pd.DataFrame({"feature": feature_names, "importance": fi}).sort_values("importance", ascending=False)
        plt.figure(figsize=(8, max(3, 0.4 * len(feature_names))))
        sns.barplot(x="importance", y="feature", data=fi_df)
        plt.title("Feature Importances")
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()

def plot_confusion_matrix(y_true, y_pred, out_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Fail","Pass"], yticklabels=["Fail","Pass"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

# ---------- Main ----------
def main():
    ensure_folders()
    df = load_dataset(data_path)
    X, y_reg, y_clf, feature_names = prepare_features_and_targets(df)

    X_train, X_test, yreg_train, yreg_test, yclf_train, yclf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )

    X_train_enc, X_test_enc = encode_categorical_if_any(X_train, X_test, pd.concat([X_train, X_test], axis=0))

    # Regression
    reg_metrics = train_and_evaluate_regression(X_train_enc, X_test_enc, yreg_train, yreg_test)
    reg_df = pd.DataFrame(reg_metrics).T
    reg_df.to_csv("../artifacts/regression_metrics.csv", index=True)

    best_reg_name = reg_df.sort_values("RMSE").index[0]
    best_reg_model = joblib.load(f"../artifacts/{best_reg_name}.pkl")
    best_reg_preds = best_reg_model.predict(X_test_enc)
    plot_actual_vs_predicted(yreg_test, best_reg_preds, "../plots/actual_vs_predicted_best_regressor.png")
    plot_feature_importances(best_reg_model, list(X_test_enc.columns), "../plots/feature_importances_best_regressor.png")

    # Classification
    clf_metrics = train_and_evaluate_classification(X_train_enc, X_test_enc, yclf_train, yclf_test)
    clf_df = pd.DataFrame(clf_metrics).T
    clf_df.to_csv("../artifacts/classification_metrics.csv", index=True)

    best_clf_name = clf_df.sort_values("F1", ascending=False).index[0]
    best_clf_model = joblib.load(f"../artifacts/{best_clf_name}.pkl")
    best_clf_preds = best_clf_model.predict(X_test_enc)
    plot_confusion_matrix(yclf_test, best_clf_preds, "../plots/confusion_matrix_best_classifier.png")

    # Save best models
    best_reg_path = "../artifacts/best_regressor.pkl"
    best_clf_path = "../artifacts/best_classifier.pkl"
    joblib.dump(best_reg_model, best_reg_path)
    joblib.dump(best_clf_model, best_clf_path)

    # Save report
    report = {
        "regression_metrics": reg_metrics,
        "classification_metrics": clf_metrics,
        "best_regressor": best_reg_name,
        "best_classifier": best_clf_name,
        "pass_threshold": pass_threshold,
        "features": feature_names
    }
    with open("../artifacts/model_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # Model Comparison Plots
    plt.figure(figsize=(8,5))
    reg_melt = reg_df.reset_index().melt(id_vars='index', value_vars=['MAE','RMSE','R2'])
    sns.barplot(x='index', y='value', hue='variable', data=reg_melt)
    plt.title("Regression Models Comparison")
    plt.xlabel("Model")
    plt.ylabel("Metric Value")
    plt.legend(title="Metric")
    plt.tight_layout()
    plt.savefig("../plots/regression_models_comparison.png")
    plt.close()

    plt.figure(figsize=(8,5))
    clf_melt = clf_df.reset_index().melt(id_vars='index', value_vars=['Accuracy','Precision','Recall','F1'])
    sns.barplot(x='index', y='value', hue='variable', data=clf_melt)
    plt.title("Classification Models Comparison")
    plt.xlabel("Model")
    plt.ylabel("Metric Value")
    plt.legend(title="Metric")
    plt.tight_layout()
    plt.savefig("../plots/classification_models_comparison.png")
    plt.close()

    print("\n✅ Training Complete.")
    print("Regression metrics:\n", reg_df)
    print("\nClassification metrics:\n", clf_df)
    print(f"\nBest Regressor: {best_reg_name}")
    print(f"Best Classifier: {best_clf_name}")
    print(f"✅ Saved best models: {best_reg_path}, {best_clf_path}")

if __name__ == "__main__":
    main()
