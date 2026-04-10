from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import yfinance as yf
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

app = FastAPI()

# CORS (important)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
model = tf.keras.models.load_model("model.keras")
scaler = joblib.load("scaler.pkl")

# Prediction
def predict_future(model, scaled_data, scaler, days):
    future = []
    current = scaled_data[-60:]

    for _ in range(days):
        pred = model.predict(current.reshape(1,60,1), verbose=0)
        future.append(pred[0][0])
        current = np.append(current[1:], pred, axis=0)

    return scaler.inverse_transform(np.array(future).reshape(-1,1)).flatten()

@app.get("/stock/{symbol}")
def get_stock(symbol: str):

    data = yf.download(symbol, period="2y")
    data = data[['Close']].dropna()

    if len(data) < 60:
        return {"error": "Not enough data"}

    scaled_data = scaler.transform(data)

    # historical
    historical = [
        {"date": str(idx.date()), "close": float(val)}
        for idx, val in zip(data.index[-60:], data['Close'][-60:])
    ]

    # predictions
    week_pred = predict_future(model, scaled_data, scaler, 7)
    month_pred = predict_future(model, scaled_data, scaler, 30)

    future_dates = pd.date_range(data.index[-1], periods=31)[1:]

    predictions = []
    for i, d in enumerate(future_dates):
        predictions.append({
            "date": str(d.date()),
            "weekPred": float(week_pred[i]) if i < 7 else None,
            "monthPred": float(month_pred[i])
        })

    return {
        "historical": historical,
        "predictions": predictions,
        "current_price": float(data['Close'].iloc[-1])
    }