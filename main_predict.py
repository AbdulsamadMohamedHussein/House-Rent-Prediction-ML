import joblib
import pandas as pd

# 1. Because the .pkl file is in the SAME folder as this script,
#    we just use a simple relative path:
MODEL_PATH = "xgboost_model.pkl"

print("Loading model from:", MODEL_PATH)

# 2. Load the saved pipeline/model
model = joblib.load(MODEL_PATH)
print("Model loaded successfully ✅")

# 3. Example input to test that prediction works
example = {
    "BHK": 2,
    "Size": 1000,
    "Area Type": "Super Area",
    "City": "Mumbai",
    "Furnishing Status": "Semi-Furnished",
    "Tenant Preferred": "Bachelors/Family",
    "Bathroom": 2,
    "Point of Contact": "Contact Owner",

    # 🔹 ADD THE MISSING REQUIRED COLUMNS
    "Area Locality": "Andheri East",
    "current_floor": 3,
    "total_floors": 10,
}


df = pd.DataFrame([example])

print("\nMaking prediction for example input...")
pred = model.predict(df)[0]
print(f"\nPredicted Rent: {pred:.2f}")
