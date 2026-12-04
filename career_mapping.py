import pandas as pd

df = pd.read_csv("Career_Path_Dataset_with_Career.csv")

career_mapping = (
    df.groupby("Fields_of_Interest")["Suggested_Career_Path"]
    .unique()
)

print("\n========== CAREER MAPPING ==========\n")

for interest, careers in career_mapping.items():

    print(f"\n{interest}")

    for career in sorted(careers):
        print("  -", career)

print("\n========== TOTAL ==========")

print("Interest categories:", len(career_mapping))
print("Career options:", df["Suggested_Career_Path"].nunique())