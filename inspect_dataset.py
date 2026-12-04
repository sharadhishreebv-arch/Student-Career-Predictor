
import pandas as pd

df = pd.read_csv("Career_Path_Dataset_with_Career.csv")

print("\n========== CAREER OPTIONS ==========")

print(df["Suggested_Career_Path"].value_counts())

print("\nTotal career categories:")
print(df["Suggested_Career_Path"].nunique())

print("\n========== FEATURE DETAILS ==========")

for column in df.columns:
    print(f"\n{column}")
    print("Unique values:", df[column].nunique())
    print("Examples:", df[column].dropna().unique()[:5])

print("\n========== DATASET CHECK COMPLETED ==========")
