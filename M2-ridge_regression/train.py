import pandas as pd
import pickle
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer

# Load training data
df = pd.read_excel("../../House prices/train_house_rent.xlsx")

# Split features & target
X = df.drop(columns=["Rent"])
y = df["Rent"]

# Columns
categorical_cols = [
    "City", "Area Type", "Area Locality",
    "Furnishing Status", "Tenant Preferred", "Point of Contact"
]

numeric_cols = ["BHK", "Size", "Bathroom", "current_floor", "total_floors"]

# Preprocessor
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

# Ridge Regression Model
model = Ridge(alpha=1.0)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# Train
pipeline.fit(X, y)

# Save model
pickle.dump(pipeline, open("../../RESULTS/M2/ridge_model.pkl", "wb"))

print("\nRIDGE REGRESSION TRAINING COMPLETE ✔✔")
print("Saved model → RESULTS/M2/ridge_model.pkl")
