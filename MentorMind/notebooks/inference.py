# inference.py
import pandas as pd
import joblib
import os

ARTIFACT_DIR = "../artifacts"
DATA_PATH = "cleaned_student_exam_scores.csv"
OUTPUT_PATH = "../artifacts/inference_results.csv"


def loadModels():
    reg_path = os.path.join(ARTIFACT_DIR, "tuned_best_regressor.pkl")
    clf_path = os.path.join(ARTIFACT_DIR, "tuned_best_classifier.pkl")

    if not (os.path.exists(reg_path) and os.path.exists(clf_path)):
        raise FileNotFoundError("❌ Tuned models not found. Run Day 5 first.")

    reg_model = joblib.load(reg_path)
    clf_model = joblib.load(clf_path)

    print("✅ Models loaded successfully.")
    return reg_model, clf_model


def predictNewData(df, reg_model, clf_model):
    # Ensure we only use the same features seen during training
    reg_features = reg_model.feature_names_in_
    clf_features = clf_model.feature_names_in_

    # Create safe copies to avoid pandas warnings
    reg_df = df[reg_features].copy()
    clf_df = df[clf_features].copy()

    # Predict exam score first
    df.loc[:, "predicted_score"] = reg_model.predict(reg_df)

    # Predict pass/fail next — using only features classifier expects
    df.loc[:, "predicted_pass"] = clf_model.predict(clf_df)

    return df


def main():
    print("📊 Running Inference Pipeline...")

    reg_model, clf_model = loadModels()

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("❌ Missing data file for inference.")

    df = pd.read_csv(DATA_PATH)
    print(f"✅ Loaded data: {df.shape[0]} rows")

    # Generate predictions
    results = predictNewData(df, reg_model, clf_model)

    # Save output
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print(f"🎯 Inference complete! Results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
