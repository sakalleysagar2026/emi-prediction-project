from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()

# Load model
model = joblib.load("model/model.pkl")

@app.get("/")
def home():
    return {"message": "EMI Prediction API is running"}

@app.post("/predict")
def predict(data: dict):   # ✅ IMPORTANT: data (NOT file)
    try:
        features = np.array([[
    float(data["Income"]),          # ✅ ADD THIS
    float(data["Loan_Amount"]),
    float(data["Loan_Term_Months"]),
    float(data["Credit_Score"]),
    float(data["Interest_Rate"]),
    float(data["Existing_EMI"])
]])
        prediction = model.predict(features)[0]

        return {"Predicted_EMI": round(prediction, 2)}

    except Exception as e:
        return {"error": str(e)}
    