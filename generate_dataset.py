
import pandas as pd
import numpy as np

# Create a random number generator
rng = np.random.default_rng(42)

# Career skill profiles
career_profiles = {
    "AI Engineer": {
        "Math": 85, "Science": 85, "Computer": 95,
        "Communication": 75, "Creativity": 80,
        "Interest": "Technology"
    },
    "Data Scientist": {
        "Math": 95, "Science": 90, "Computer": 90,
        "Communication": 75, "Creativity": 75,
        "Interest": "Technology"
    },
    "Software Developer": {
        "Math": 80, "Science": 75, "Computer": 95,
        "Communication": 75, "Creativity": 80,
        "Interest": "Technology"
    },
    "Web Developer": {
        "Math": 70, "Science": 65, "Computer": 90,
        "Communication": 80, "Creativity": 85,
        "Interest": "Technology"
    },
    "Data Analyst": {
        "Math": 80, "Science": 70, "Computer": 80,
        "Communication": 90, "Creativity": 80,
        "Interest": "Management"
    },
    "Graphic Designer": {
        "Math": 55, "Science": 55, "Computer": 65,
        "Communication": 80, "Creativity": 95,
        "Interest": "Arts"
    },
    "UI UX Designer": {
        "Math": 65, "Science": 60, "Computer": 75,
        "Communication": 90, "Creativity": 95,
        "Interest": "Arts"
    }
}

records = []

# Generate 150 sample records for each career
for career, profile in career_profiles.items():

    for _ in range(150):

        record = {}

        for subject in [
            "Math", "Science", "Computer",
            "Communication", "Creativity"
        ]:
            score = rng.normal(profile[subject], 10)
            record[subject] = int(np.clip(score, 0, 100))

        record["Interest"] = profile["Interest"]
        record["Career"] = career

        records.append(record)

# Create DataFrame
df = pd.DataFrame(records)

# Shuffle the records
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save dataset
df.to_csv("student_data.csv", index=False)

print("Dataset generated successfully!")
print("Total student records:", len(df))
print("\nCareer distribution:")
print(df["Career"].value_counts())
print("\nFirst five records:")
print(df.head())
