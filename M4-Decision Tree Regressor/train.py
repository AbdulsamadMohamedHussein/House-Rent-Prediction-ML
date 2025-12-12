import pandas as pd
import pickle
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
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

# Decision Tree Model
model = DecisionTreeRegressor(random_state=42)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# Train
pipeline.fit(X, y)

# Save Model
pickle.dump(pipeline, open("../../RESULTS/M4/decision_tree_model.pkl", "wb"))

print("\nDECISION TREE TRAINING COMPLETE ✔✔")
print("Saved model → RESULTS/M4/decision_tree_model.pkl")
