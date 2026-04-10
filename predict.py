import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import joblib

# 1. Load model + scaler
model = tf.keras.models.load_model("model.keras")
scaler = joblib.load("scaler.pkl")

# 2. Load data
data = yf.download("RELIANCE.NS", period="2y")
data = data[['Close']]
data.dropna(inplace=True)

# 3. Scale
scaled_data = scaler.transform(data)

# 4. Create sequences
X = []
for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i])

X = np.array(X)
X = X.reshape(X.shape[0], X.shape[1], 1)

# 5. Predict
predictions = model.predict(X)
predictions = scaler.inverse_transform(predictions)

# 6. Plot
actual = data.values[60:]

plt.figure(figsize=(10,5))
plt.plot(actual, label="Actual Price")
plt.plot(predictions, label="Predicted Price")
plt.legend()
plt.title("Stock Price Prediction")
plt.xlabel("Time")
plt.ylabel("Price")
plt.show()