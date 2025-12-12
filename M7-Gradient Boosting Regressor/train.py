import pandas as pd
import pickle
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer

# Load training data
df = pd.read_excel("../../House prices/train_house_rent.xlsx")

# Features & Target
X = df.drop(columns=["Rent"])
y = df["Rent"]

# Column Lists
categorical_cols = [
    "City", "Area Type", "Area Locality",
    "Furnishing Status", "Tenant Preferred", "Point of Contact"
]

numeric_cols = ["BHK", "Size", "Bathroom", "current_floor", "total_floors"]

# Preprocessing Pipeline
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

# Gradient Boosting Model
model = GradientBoostingRegressor(random_state=42)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# Train model
pipeline.fit(X, y)

# Save trained model
pickle.dump(pipeline, open("../../RESULTS/M7/gradient_boosting_model.pkl", "wb"))

print("\nGRADIENT BOOSTING TRAINING COMPLETE ✔✔")
print("Saved model → RESULTS/M7/gradient_boosting_model.pkl")
