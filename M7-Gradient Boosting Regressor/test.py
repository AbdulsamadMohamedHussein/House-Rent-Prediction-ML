import pandas as pd
import pickle
from sklearn.metrics import mean_squared_error
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Save path
save_path = "../../RESULTS/M7/"
os.makedirs(save_path, exist_ok=True)

# Load test dataset
df = pd.read_excel("../../House prices/test_house_rent.xlsx")

X_test = df.drop(columns=["Rent"])
y_test = df["Rent"]

# Load model
model = pickle.load(open("../../RESULTS/M7/gradient_boosting_model.pkl", "rb"))

# Predict
predictions = model.predict(X_test)

# Results DataFrame
results = pd.DataFrame({
    "Actual Rent": y_test,
    "Predicted Rent": predictions
})

print("\nGRADIENT BOOSTING PREDICTIONS (first 5):")
print(results.head())

# RMSE
rmse = np.sqrt(mean_squared_error(y_test, predictions))
print("\nGradient Boosting RMSE:", rmse)

# Save results file
results.to_excel(save_path + "gradient_boosting_results.xlsx", index=False)
print("\nResults saved → RESULTS/M7/gradient_boosting_results.xlsx")

# =============================
#     SAVE REGRESSION PLOTS
# =============================

# 1. Actual vs Predicted Plot
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test, y=predictions, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual Rent")
plt.ylabel("Predicted Rent")
plt.title("Actual vs Predicted Rent")
plt.tight_layout()
plt.savefig(save_path + "actual_vs_predicted.png")
plt.close()

# 2. Residual Plot
residuals = y_test - predictions
plt.figure(figsize=(8,6))
sns.scatterplot(x=predictions, y=residuals, alpha=0.6)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted Rent")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.tight_layout()
plt.savefig(save_path + "residual_plot.png")
plt.close()

# 3. Error Distribution Plot
plt.figure(figsize=(8,6))
sns.histplot(residuals, kde=True, bins=30)
plt.xlabel("Error (Actual - Predicted)")
plt.title("Error Distribution")
plt.tight_layout()
plt.savefig(save_path + "error_distribution.png")
plt.close()

print("\nALL PLOTS SAVED → RESULTS/M7/ ✔✔")
