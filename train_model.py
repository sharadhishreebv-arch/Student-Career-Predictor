
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
df = pd.read_csv("Career_Path_Dataset_with_Career.csv")

print("Dataset loaded:", df.shape)

# 2. Select input and output
X = df[["Fields_of_Interest"]]
y = df["Suggested_Career_Path"]

# 3. Remove missing values
valid = X["Fields_of_Interest"].notna() & y.notna()
X = X.loc[valid]
y = y.loc[valid]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Create ML pipeline
model = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore")),

    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])

# 6. Train model
print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

# 7. Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== FINAL MODEL RESULTS ==========")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Career categories:", y.nunique())

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# 8. Save model
joblib.dump(model, "career_model.pkl")

print("\nModel saved successfully!")
