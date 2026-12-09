
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

print("Loading dataset...")

df = pd.read_csv("crop_yield.csv")
df.columns = df.columns.str.strip()

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

categorical = ["Crop", "Season", "State"]
numerical = [
    "Crop_Year", "Area", "Production",
    "Annual_Rainfall", "Fertilizer", "Pesticide"
]

features = categorical + numerical

X = df[features]
y = df["Yield"]

preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)
], remainder="passthrough")

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

print("Training model... Please wait.")

model.fit(X, y)

joblib.dump(model, "crop_yield_model.pkl")

print("SUCCESS! Model saved as crop_yield_model.pkl")
