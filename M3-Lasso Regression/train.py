import pandas as pd
import pickle
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Lasso
from sklearn.impute import SimpleImputer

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

# Lasso Regression Model
model = Lasso(alpha=0.0001)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# Train Model
pipeline.fit(X, y)

# Save model
pickle.dump(pipeline, open("../../RESULTS/M3/lasso_model.pkl", "wb"))

print("\nLASSO REGRESSION TRAINING COMPLETE ✔✔")
print("Saved model → RESULTS/M3/lasso_model.pkl")
