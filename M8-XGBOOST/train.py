import pandas as pd
import pickle
import os
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor

# Create save folder
save_path = "../../RESULTS/M8/"
os.makedirs(save_path, exist_ok=True)

# Load training data
df = pd.read_excel("../../House prices/train_house_rent.xlsx")

# Features & Target
X = df.drop(columns=["Rent"])
y = df["Rent"]

# Columns
categorical_cols = [
    "City", "Area Type", "Area Locality",
    "Furnishing Status", "Tenant Preferred", "Point of Contact"
]

numeric_cols = ["BHK", "Size", "Bathroom", "current_floor", "total_floors"]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols),

        ("num", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_cols)
    ]
)

# XGBoost Model
model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# Train model
pipeline.fit(X, y)

# Save model
pickle.dump(pipeline, open(save_path + "xgboost_model.pkl", "wb"))

print("\nXGBOOST TRAINING COMPLETE ✔✔")
print("Saved model →", save_path + "xgboost_model.pkl")
