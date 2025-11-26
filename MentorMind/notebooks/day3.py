import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    df = pd.read_csv("cleaned_student_exam_scores.csv")

    # Example engineered features
    if "study_hours" in df.columns and "sleep_hours" in df.columns:
        df["study_sleep_ratio"] = df["study_hours"] / (df["sleep_hours"] + 1)

    # Train-test split
    X = df.drop(columns=["exam_score"])
    y = df["exam_score"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    X_train.to_csv("../artifacts/X_train.csv", index=False)
    X_test.to_csv("../artifacts/X_test.csv", index=False)
    y_train.to_csv("../artifacts/y_train.csv", index=False)
    y_test.to_csv("../artifacts/y_test.csv", index=False)

    print("✅ Feature engineering complete. Train/Test files saved in ../artifacts")

if __name__ == "__main__":
    main()
