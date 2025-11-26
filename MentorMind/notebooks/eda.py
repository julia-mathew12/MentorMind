# Step 2: Exploratory Data Analysis (EDA) With Visualization Saving

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv("cleaned_student_exam_scores.csv")

# Show first few rows
print("Head of Dataset:")
print(df.head())

# Basic Information
print("\nDataset Info:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Create a folder to save plots (optional)
import os
if not os.path.exists("eda_plots"):
    os.makedirs("eda_plots")

# ============= VISUALIZATIONS WITH SAVING ============= #

# 1. Histogram of all numerical columns
df.hist(figsize=(12, 8))
plt.tight_layout()
plt.savefig("eda_plots/histograms.png")
plt.show()

# 2. Pairplot to explore relationships
sns.pairplot(df, diag_kind='kde')
plt.savefig("eda_plots/pairplot.png")
plt.show()

# 3. Heatmap of Correlation Matrix
# ✅ Correlation Heatmap only on numeric columns
plt.figure(figsize=(10, 6))
numeric_df = df.select_dtypes(include=['int64', 'float64'])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap (Numeric Features Only)")
plt.savefig("eda_plots/correlation_heatmap.png")
plt.show()


# 4. Count plot of target column (Change 'target_column' to your actual column)
target_col = "target_column"  # change this
if target_col in df.columns:
    plt.figure(figsize=(6, 4))
    sns.countplot(x=df[target_col])
    plt.title("Target Distribution")
    plt.savefig("eda_plots/target_distribution.png")
    plt.show()

print("\n✅ EDA Completed & Visualizations Saved in 'eda_plots' Folder!")
