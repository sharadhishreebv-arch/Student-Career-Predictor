
import pandas as pd
from collections import Counter

df = pd.read_csv("Career_Path_Dataset_with_Career.csv")

print("\n========== CAREER RELATIONSHIP ANALYSIS ==========")

# 1. Career vs field of interest
print("\n1. Career and Field of Interest:")

print(pd.crosstab(
    df["Fields_of_Interest"],
    df["Suggested_Career_Path"]
).to_string())

# 2. Most common technical skills
print("\n2. Most common technical skills:")

skills = []

for value in df["Technical_Skills"].dropna():
    skills.extend([
        item.strip()
        for item in str(value).split(",")
        if item.strip()
    ])

print(Counter(skills).most_common(20))

# 3. Most common skills for each career
print("\n3. Top technical skills by career:")

for career in sorted(df["Suggested_Career_Path"].unique()):
    subset = df[df["Suggested_Career_Path"] == career]

    career_skills = []

    for value in subset["Technical_Skills"].dropna():
        career_skills.extend([
            item.strip()
            for item in str(value).split(",")
            if item.strip()
        ])

    print("\n", career)
    print(Counter(career_skills).most_common(5))

# 4. Career distribution by interest
print("\n4. Career distribution by interest:")

for interest in sorted(df["Fields_of_Interest"].unique()):
    subset = df[df["Fields_of_Interest"] == interest]

    print("\n", interest)
    print(subset["Suggested_Career_Path"].value_counts().head(5))

print("\nAnalysis completed!")
