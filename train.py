import yfinance as yf
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import joblib

# =========================
# LOAD DATA
# =========================
symbol = "RELIANCE.NS"

data = yf.download(symbol, period="5y")
data = data[['Close']]
data.dropna(inplace=True)

# =========================
# SCALE
# =========================
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# =========================
# SEQUENCES
# =========================
X, y = [], []

for i in range(60, len(scaled_data)):
    X.append(scaled_data[i-60:i])
    y.append(scaled_data[i])

X, y = np.array(X), np.array(y)
X = X.reshape(X.shape[0], X.shape[1], 1)

# =========================
# SPLIT
# =========================
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# =========================
# MODEL
# =========================
model = tf.keras.Sequential([
    tf.keras.layers.LSTM(64, return_sequences=True, input_shape=(60,1)),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer='adam', loss='mean_squared_error')

# =========================
# TRAIN
# =========================
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=16,
    validation_data=(X_test, y_test),
    callbacks=[early_stop]
)

# =========================
# EVALUATE
# =========================
pred = model.predict(X_test)
pred = scaler.inverse_transform(pred)

actual = scaler.inverse_transform(y_test)

rmse = np.sqrt(mean_squared_error(actual, pred))
print("RMSE:", rmse)

# =========================
# SAVE
# =========================
model.save("model.keras")
joblib.dump(scaler, "scaler.pkl")

print("✅ Training complete & model saved")