
import pandas as pd

df = pd.read_csv("Career_Path_Dataset_with_Career.csv")

target = "Suggested_Career_Path"

print("\n========== DATASET ANALYSIS ==========")

print("\n1. Missing values:")
print(df.isnull().sum())

print("\n2. Career distribution:")
print(df[target].value_counts())

print("\n3. Unique values in each column:")
for col in df.columns:
    print(f"{col}: {df[col].nunique()}")

print("\n4. Sample records:")
print(df.head(5).to_string())

print("\n5. Average CGPA by career:")
print(
    df.groupby(target)["Grade_CGPA_Percentage"]
    .mean()
    .sort_values(ascending=False)
)

print("\n6. Dataset analysis completed!")
