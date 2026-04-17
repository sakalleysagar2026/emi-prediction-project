import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

# -------------------------------
# 1. Load Dataset
# -------------------------------
try:
    df = pd.read_csv("data/finance_loan_dataset_12000.csv")
    print("✅ Dataset loaded successfully!")
except Exception as e:
    print("❌ Error loading dataset:", e)
    exit()

# -------------------------------
# 2. Preview Data
# -------------------------------
print("\n🔍 Dataset Preview:")
print(df.head())

# -------------------------------
# 3. Feature Selection
# -------------------------------
features = [
    'Income',
    'Loan_Amount',
    'Loan_Term_Months',
    'Credit_Score',
    'Interest_Rate',
    'Existing_EMI'
]

target = 'EMI'

X = df[features]
y = df[target]

# -------------------------------
# 4. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 5. Train Model
# -------------------------------
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("\n✅ Model trained successfully!")

# -------------------------------
# 6. Evaluation
# -------------------------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 Model Performance:")
print(f"MAE: {mae:.2f}")
print(f"R2 Score: {r2:.4f}")

# -------------------------------
# 7. Save Model
# -------------------------------
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/model.pkl")
print("\n💾 Model saved at: model/model.pkl")

# -------------------------------
# 8. Feature Importance
# -------------------------------
importances = model.feature_importances_
feature_importance = pd.Series(importances, index=features)

print("\n📌 Feature Importance:")
print(feature_importance.sort_values(ascending=False))