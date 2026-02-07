# ============================================
# Advanced Time Series Forecasting with Attention-LSTM
# ============================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, RepeatVector,
    TimeDistributed, Activation, Dot, Concatenate
)
from tensorflow.keras.optimizers import Adam
import math
import random

# -----------------------------
# Reproducibility
# -----------------------------
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# -----------------------------
# 1. Synthetic Data Generation
# -----------------------------
def generate_multivariate_series(n_steps=1500):
    t = np.arange(n_steps)

    trend = 0.005 * t
    seasonality = np.sin(2 * np.pi * t / 50)
    noise = np.random.normal(0, 0.2, n_steps)

    feature_1 = trend + seasonality + noise
    feature_2 = trend * 0.5 + np.sin(2 * np.pi * t / 30) + noise * 0.5
    feature_3 = trend * 0.3 + np.cos(2 * np.pi * t / 70) + noise * 0.3

    target = (
        0.6 * feature_1 +
        0.3 * feature_2 +
        0.1 * feature_3 +
        np.random.normal(0, 0.1, n_steps)
    )

    data = np.vstack([feature_1, feature_2, feature_3, target]).T
    return data

data = generate_multivariate_series()

# -----------------------------
# 2. Scaling
# -----------------------------
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# -----------------------------
# 3. Windowing
# -----------------------------
def create_sequences(data, input_len=60, output_len=50):
    X, y = [], []
    for i in range(len(data) - input_len - output_len):
        X.append(data[i:i+input_len, :-1])
        y.append(data[i+input_len:i+input_len+output_len, -1])
    return np.array(X), np.array(y)

INPUT_LEN = 60
OUTPUT_LEN = 50

X, y = create_sequences(data_scaled, INPUT_LEN, OUTPUT_LEN)

# -----------------------------
# 4. Train/Test Split
# -----------------------------
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# -----------------------------
# 5. Baseline LSTM Model
# -----------------------------
def build_baseline_lstm():
    model = tf.keras.Sequential([
        LSTM(64, activation='tanh', input_shape=(INPUT_LEN, 3)),
        Dense(OUTPUT_LEN)
    ])
    model.compile(
        optimizer=Adam(0.001),
        loss='mse'
    )
    return model

baseline_model = build_baseline_lstm()
baseline_model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# -----------------------------
# 6. Attention-Based Seq2Seq Model
# -----------------------------
def build_attention_lstm():
    encoder_inputs = Input(shape=(INPUT_LEN, 3))
    encoder_lstm = LSTM(64, return_sequences=True, return_state=True)
    encoder_outputs, state_h, state_c = encoder_lstm(encoder_inputs)

    decoder_inputs = RepeatVector(OUTPUT_LEN)(state_h)
    decoder_lstm = LSTM(64, return_sequences=True)
    decoder_outputs = decoder_lstm(decoder_inputs, initial_state=[state_h, state_c])

    attention = Dot(axes=[2, 2])([decoder_outputs, encoder_outputs])
    attention = Activation('softmax')(attention)

    context = Dot(axes=[2, 1])([attention, encoder_outputs])
    decoder_combined = Concatenate(axis=-1)([context, decoder_outputs])

    outputs = TimeDistributed(Dense(1))(decoder_combined)

    model = Model(encoder_inputs, outputs)
    model.compile(
        optimizer=Adam(0.001),
        loss='mse'
    )

    return model, attention

attention_model, attention_layer = build_attention_lstm()

attention_model.fit(
    X_train, y_train[..., np.newaxis],
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# -----------------------------
# 7. Evaluation Metrics
# -----------------------------
def evaluate(model, X_test, y_test, attention=False):
    if attention:
        preds = model.predict(X_test).squeeze()
    else:
        preds = model.predict(X_test)

    rmse = math.sqrt(mean_squared_error(y_test.flatten(), preds.flatten()))
    mae = mean_absolute_error(y_test.flatten(), preds.flatten())
    return rmse, mae

baseline_rmse, baseline_mae = evaluate(baseline_model, X_test, y_test)
attention_rmse, attention_mae = evaluate(attention_model, X_test, y_test, attention=True)

print("\nPerformance Comparison")
print("----------------------")
print(f"Baseline LSTM   RMSE: {baseline_rmse:.4f}, MAE: {baseline_mae:.4f}")
print(f"Attention LSTM  RMSE: {attention_rmse:.4f}, MAE: {attention_mae:.4f}")

# -----------------------------
# 8. Attention Visualization
# -----------------------------
attention_extractor = Model(
    inputs=attention_model.input,
    outputs=attention_layer
)

sample_attention = attention_extractor.predict(X_test[:1])[0]

plt.figure(figsize=(10, 4))
plt.imshow(sample_attention, aspect='auto', cmap='viridis')
plt.colorbar(label='Attention Weight')
plt.xlabel('Encoder Time Steps')
plt.ylabel('Decoder Time Steps')
plt.title('Learned Attention Weights')
plt.tight_layout()
plt.show()
