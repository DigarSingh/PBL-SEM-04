import joblib
import sys

try:
    model = joblib.load(r"d:\PBL SEM 04\backend\models\crime_model.pkl")
    print(type(model))
    if hasattr(model, "feature_names_in_"):
        print("Features expected:", model.feature_names_in_)
    else:
        print("Model doesn't have feature_names_in_")
except Exception as e:
    print("Error:", e)
