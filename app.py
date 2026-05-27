from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Загружаем модель и артефакты
model = joblib.load("models/rf_price_model.pkl")
label_encoders = joblib.load("models/label_encoders.pkl")
scaler = joblib.load("models/scaler.pkl")

# Получаем список признаков в том же порядке, что при обучении
feature_cols = scaler.feature_names_in_.tolist()

@app.route('/invocations', methods=['POST'])
def predict():
    data = request.json['inputs']  # ожидаем {"inputs": [[...], [...]]}
    df = pd.DataFrame(data, columns=feature_cols)
    # Применяем label encoding к категориальным колонкам
    for col, le in label_encoders.items():
        if col in df.columns:
            df[col] = le.transform(df[col].astype(str))
    # Масштабируем
    X_scaled = scaler.transform(df)
    preds = model.predict(X_scaled)
    return jsonify(predictions=preds.tolist())

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5003)
