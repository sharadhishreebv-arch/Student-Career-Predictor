import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("Career_Path_Dataset_with_Career.csv")

y = df["Suggested_Career_Path"]

feature_groups = {
    "Interest only": ["Fields_of_Interest"],

    "Interest + Education": [
        "Fields_of_Interest",
        "Highest_qualification",
        "Stream",
        "Current_Academic_Level"
    ],

    "Interest + Skills": [
        "Fields_of_Interest",
        "Technical_Skills",
        "Soft_Skills",
        "Skills_Gained"
    ],

    "All features": [
        col for col in df.columns
        if col != "Suggested_Career_Path"
    ]
}

for name, features in feature_groups.items():

    X = df[features]

    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()

    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions) * 100

    print(f"{name}: {accuracy:.2f}%")