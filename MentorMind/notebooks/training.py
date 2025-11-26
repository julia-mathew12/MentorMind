import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("cleaned_student_exam_scores.csv")

# Features & Target
X = df.drop(["student_id", "exam_score"], axis=1)
y = df["exam_score"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Evaluation Results:")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("R² Score:", r2)

import matplotlib.pyplot as plt
import seaborn as sns

# Feature Importance for Linear Regression
importance = model.coef_
feature_names = X.columns

plt.figure(figsize=(8,5))
sns.barplot(x=importance, y=feature_names)
plt.title("Feature Importance in Predicting Exam Score")
plt.xlabel("Coefficient Value")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Exam Scores")
plt.ylabel("Predicted Exam Scores")
plt.title("Actual vs Predicted Exam Score")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.close()

import joblib

joblib.dump(model, "student_score_predictor.pkl")
print("✅ Model saved as student_score_predictor.pkl")
