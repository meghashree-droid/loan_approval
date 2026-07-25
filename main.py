import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Create folders if they don't exist
os.makedirs("models", exist_ok=True)
os.makedirs("output", exist_ok=True)

# -------------------------------
# Load Dataset
# -------------------------------

df = pd.read_csv("dataset/load_data.csv")

print("=" * 60)
print("Loan Approval Prediction System")
print("=" * 60)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# -------------------------------
# Handle Missing Values
# -------------------------------

cat_cols = df.select_dtypes(include="object").columns

num_cols = df.select_dtypes(exclude="object").columns

cat_imputer = SimpleImputer(strategy="most_frequent")
num_imputer = SimpleImputer(strategy="mean")

df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])
df[num_cols] = num_imputer.fit_transform(df[num_cols])

# -------------------------------
# Encode Categorical Columns
# -------------------------------

label_encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# -------------------------------
# Split Features & Target
# -------------------------------

df = df.drop("Loan_ID", axis=1)

X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Train Model
# -------------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------------
# Prediction
# -------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# -------------------------------
# Save Model
# -------------------------------

joblib.dump(model, "models/loan_model.pkl")
joblib.dump(label_encoders, "models/label_encoders.pkl")

print("\nModel saved successfully!")

# -------------------------------
# Save Report
# -------------------------------

with open("report.txt", "w") as file:

    file.write("LOAN APPROVAL PREDICTION REPORT\n")
    file.write("=" * 50)

    file.write("\n\nDataset Shape:\n")
    file.write(str(df.shape))

    file.write("\n\nColumns:\n")

    for col in df.columns:
        file.write(f"\n- {col}")

    file.write("\n\nAccuracy:\n")
    file.write(str(round(accuracy * 100, 2)) + "%")

    file.write("\n\nClassification Report\n")
    file.write(classification_report(y_test, y_pred))

    file.write("\n\nConfusion Matrix\n")
    file.write(str(confusion_matrix(y_test, y_pred)))

    file.write("\n\nConclusion\n")
    file.write(
        "\nThe Random Forest model was trained successfully "
        "and can predict whether a loan application is likely "
        "to be approved or rejected."
    )

print("\nReport Generated Successfully!")

# -------------------------------
# Save Processed Dataset
# -------------------------------

df.to_csv("output/processed_loan_data.csv", index=False)

print("\nProcessed dataset saved!")

print("\nProject Completed Successfully!")