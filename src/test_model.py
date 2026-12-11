import joblib
import os

model_path = "models/random_forest_model.pkl"

if os.path.exists(model_path):
    model = joblib.load(model_path)

    print("Model loaded successfully!")
    print("Model type:", type(model).__name__)
else:
    print("Model file not found!")