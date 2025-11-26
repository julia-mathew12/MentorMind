import pandas as pd

# Function to load dataset
def LoadDataset(filePath):
    print("Loading dataset...")
    df = pd.read_csv(filePath)
    print("Dataset loaded successfully!")
    return df

# Function to inspect dataset structure
def InspectDataset(df):
    print("\nFirst 5 Rows:")
    print(df.head())

    print("\nDataset Info:")
    print(df.info())

    print("\nMissing Values Count:")
    print(df.isnull().sum())

# Function to clean dataset
def CleanDataset(df):
    print("\nCleaning dataset...")
    dfClean = df.dropna()  # Remove rows with missing values
    
    numericColumns = dfClean.select_dtypes(include=["int64", "float64"]).columns
    dfClean[numericColumns] = dfClean[numericColumns].clip(lower=0)  # Fix negative values if any
    
    print("Dataset cleaning completed!")
    return dfClean

# Function to save cleaned dataset
def SaveCleanedDataset(df, filePath):
    df.to_csv(filePath, index=False)
    print(f"Cleaned dataset saved to: {filePath}")

# MAIN EXECUTION
if __name__ == "__main__":
    # Correct relative path (go back one folder to find CSV)
    rawFilePath = "student_exam_scores.csv"
    cleanedFilePath = "cleaned_student_exam_scores.csv"

    dfRaw = LoadDataset(filePath=rawFilePath)
    
    InspectDataset(dfRaw)

    dfClean = CleanDataset(dfRaw)

    SaveCleanedDataset(dfClean, filePath=cleanedFilePath)

    print("\n✅ Step 1 Completed Successfully! Dataset Ready for EDA ✅")
