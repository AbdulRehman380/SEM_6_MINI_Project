import pickle
import os
import sys

# Add the directory containing features/models if needed
# but pickle.load usually works if the classes are in the main script or already imported.

models_dir = r"c:\Users\DELL\Downloads\1_1\1\models"
rf_path = os.path.join(models_dir, "random_forest_model.pkl")
lr_path = os.path.join(models_dir, "logistic_regression_model.pkl")

print(f"Checking models in {models_dir}...")

try:
    with open(rf_path, "rb") as f:
        rf_model = pickle.load(f)
    print("Random Forest model loaded successfully.")
except Exception as e:
    print(f"Error loading RF model: {e}")

try:
    with open(lr_path, "rb") as f:
        lr_model = pickle.load(f)
    print("Logistic Regression model loaded successfully.")
except Exception as e:
    print(f"Error loading LR model: {e}")

print("Done.")
