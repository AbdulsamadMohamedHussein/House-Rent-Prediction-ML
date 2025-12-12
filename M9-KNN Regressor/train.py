import pandas as pd
import pickle
import os
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor

# Create results folder
save_path = "../../RESULTS/M9/"
os.makedirs(save_path, exist_ok=True)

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
        (
            "cat",
            Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_cols
        ),
        (
            "num",
            Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_cols
        )
    ]
)

# KNN Model
model = KNeighborsRegressor(n_neighbors=5)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# Train Model
pipeline.fit(X, y)

# Save trained model
pickle.dump(pipeline, open(save_path + "knn_model.pkl", "wb"))

print("\nKNN TRAINING COMPLETE ✔✔")
print("Saved model →", save_path + "knn_model.pkl")
