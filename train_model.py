import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import mlflow
import mlflow.sklearn

data_path = "data/zara_products.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"{data_path} не найден. Сначала выполните data_fetch.py")

df = pd.read_csv(data_path)
df.dropna(inplace=True)

target_col = 'price'
y = df[target_col]

exclude_cols = [target_col, 'url', 'sku', 'mpn', 'images', 'scraped_at', 'currency', 'name', 'description']
feature_cols = [col for col in df.columns if col not in exclude_cols and df[col].dtype in ['float64', 'int64', 'object']]
X = df[feature_cols]

label_encoders = {}
for col in X.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.4f}")
print(f"MSE: {mse:.4f}")
print(f"R2 Score: {r2:.4f}")

os.makedirs("models", exist_ok=True)
model_path = os.path.join("models", "rf_price_model.pkl")
joblib.dump(model, model_path)
joblib.dump(label_encoders, os.path.join("models", "label_encoders.pkl"))
joblib.dump(scaler, os.path.join("models", "scaler.pkl"))

with open("best_model.txt", "w") as f:
    f.write(model_path)

mlflow.set_tracking_uri("file:///var/lib/jenkins/workspace/download/mlruns")
with mlflow.start_run(run_name="price_prediction"):
    mlflow.log_param("model", "RandomForestRegressor")
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)
    mlflow.sklearn.log_model(model, "model")
    print("Model logged to MLflow")

print(f"Model saved to {model_path}")
print("Training completed.")
