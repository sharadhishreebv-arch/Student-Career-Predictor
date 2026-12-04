
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("Career_Path_Dataset_with_Career.csv")

X = df[["Fields_of_Interest"]]
y = df["Suggested_Career_Path"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

print("Majority baseline accuracy:",
      round(accuracy_score(y_test, baseline_pred) * 100, 2), "%")

model = Pipeline([
    ("encoder", ColumnTransformer([
        ("interest", OneHotEncoder(handle_unknown="ignore"),
         ["Fields_of_Interest"])
    ])),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Interest-only accuracy:",
      round(accuracy_score(y_test, predictions) * 100, 2), "%")
