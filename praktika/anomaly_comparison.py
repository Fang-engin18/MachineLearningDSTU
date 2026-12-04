
import json
import numpy as np
import pandas as pd
import keras

from keras import layers
from matplotlib import pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

# ============================================================
# 1. НАСТРОЙКИ
# ============================================================

keras.utils.set_random_seed(42)

TIME_STEPS = 288
EPOCHS = 50
BATCH_SIZE = 128

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "numenta/NAB/master/data/"
)

TRAIN_URL = BASE_URL + (
    "artificialNoAnomaly/art_daily_small_noise.csv"
)

TEST_URL = BASE_URL + (
    "artificialWithAnomaly/art_daily_jumpsup.csv"
)

LABELS_URL = (
    "https://raw.githubusercontent.com/"
    "numenta/NAB/master/labels/combined_windows.json"
)

# ============================================================
# 2. ЗАГРУЗКА ДАННЫХ
# ============================================================

df_train = pd.read_csv(
    TRAIN_URL,
    parse_dates=["timestamp"],
    index_col="timestamp"
)

df_test = pd.read_csv(
    TEST_URL,
    parse_dates=["timestamp"],
    index_col="timestamp"
)

print("Training data:")
print(df_train.head())

print("\nTest data:")
print(df_test.head())

# ============================================================
# 3. НОРМАЛИЗАЦИЯ
# ============================================================

training_mean = df_train.mean()
training_std = df_train.std()

df_train_norm = (df_train - training_mean) / training_std
df_test_norm = (df_test - training_mean) / training_std

# ============================================================
# 4. СОЗДАНИЕ ПОСЛЕДОВАТЕЛЬНОСТЕЙ
# ============================================================

def create_sequences(values, time_steps=TIME_STEPS):
    sequences = []

    for i in range(len(values) - time_steps + 1):
        sequences.append(
            values[i:i + time_steps]
        )

    return np.stack(sequences)


x_train = create_sequences(df_train_norm.values)
x_test = create_sequences(df_test_norm.values)

print("\nTraining shape:", x_train.shape)
print("Testing shape:", x_test.shape)

# ============================================================
# 5. МОДЕЛЬ CNN AUTOENCODER
# ============================================================

def build_cnn_autoencoder(input_shape):

    model = keras.Sequential([
        layers.Input(shape=input_shape),

        layers.Conv1D(
            filters=32,
            kernel_size=7,
            padding="same",
            strides=2,
            activation="relu"
        ),

        layers.Dropout(0.2),

        layers.Conv1D(
            filters=16,
            kernel_size=7,
            padding="same",
            strides=2,
            activation="relu"
        ),

        layers.Conv1DTranspose(
            filters=16,
            kernel_size=7,
            padding="same",
            strides=2,
            activation="relu"
        ),

        layers.Dropout(0.2),

        layers.Conv1DTranspose(
            filters=32,
            kernel_size=7,
            padding="same",
            strides=2,
            activation="relu"
        ),

        layers.Conv1DTranspose(
            filters=1,
            kernel_size=7,
            padding="same"
        )
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse"
    )

    return model


# ============================================================
# 6. МОДЕЛЬ LSTM AUTOENCODER
# ============================================================

def build_lstm_autoencoder(input_shape):

    model = keras.Sequential([
        layers.Input(shape=input_shape),

        # Кодировщик
        layers.LSTM(
            64,
            activation="tanh",
            return_sequences=True
        ),

        layers.Dropout(0.2),

        layers.LSTM(
            32,
            activation="tanh",
            return_sequences=False
        ),

        # Повторение сжатого представления
        layers.RepeatVector(input_shape[0]),

        # Декодировщик
        layers.LSTM(
            32,
            activation="tanh",
            return_sequences=True
        ),

        layers.Dropout(0.2),

        layers.LSTM(
            64,
            activation="tanh",
            return_sequences=True
        ),

        layers.TimeDistributed(
            layers.Dense(1)
        )
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse"
    )

    return model


# ============================================================
# 7. ОБУЧЕНИЕ МОДЕЛЕЙ
# ============================================================

def train_model(model, name):

    print("\n" + "=" * 60)
    print("TRAINING:", name)
    print("=" * 60)

    model.summary()

    history = model.fit(
        x_train,
        x_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        shuffle=True,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                mode="min",
                restore_best_weights=True
            )
        ],
        verbose=1
    )

    return history


cnn_model = build_cnn_autoencoder(
    (x_train.shape[1], x_train.shape[2])
)

lstm_model = build_lstm_autoencoder(
    (x_train.shape[1], x_train.shape[2])
)

cnn_history = train_model(cnn_model, "CNN AUTOENCODER")
lstm_history = train_model(lstm_model, "LSTM AUTOENCODER")

# ============================================================
# 8. ОШИБКА ВОССТАНОВЛЕНИЯ
# ============================================================

def calculate_reconstruction_error(model, x):

    predictions = model.predict(x, verbose=0)

    mae = np.mean(
        np.abs(predictions - x),
        axis=(1, 2)
    )

    return mae


cnn_train_error = calculate_reconstruction_error(
    cnn_model, x_train
)

lstm_train_error = calculate_reconstruction_error(
    lstm_model, x_train
)

cnn_test_error = calculate_reconstruction_error(
    cnn_model, x_test
)

lstm_test_error = calculate_reconstruction_error(
    lstm_model, x_test
)

# Порог определяется по максимальной ошибке
# восстановления обучающих последовательностей.

cnn_threshold = np.max(cnn_train_error)
lstm_threshold = np.max(lstm_train_error)

print("\nCNN threshold:", cnn_threshold)
print("LSTM threshold:", lstm_threshold)

# ============================================================
# 9. ЗАГРУЗКА РАЗМЕТКИ NAB
# ============================================================

import urllib.request

with urllib.request.urlopen(LABELS_URL) as response:
    labels_data = json.loads(response.read().decode("utf-8"))

anomaly_windows = labels_data[
    "artificialWithAnomaly/art_daily_jumpsup.csv"
]

y_true = np.zeros(len(df_test), dtype=int)

for start, end in anomaly_windows:

    start = pd.to_datetime(start)
    end = pd.to_datetime(end)

    mask = (
        (df_test.index >= start) &
        (df_test.index <= end)
    )

    y_true[mask] = 1

print("\nReal anomaly points:", np.sum(y_true))

# ============================================================
# 10. ПРИВЯЗКА ОШИБКИ К ВРЕМЕННЫМ МЕТКАМ
# ============================================================

# Ошибка каждой последовательности относится
# к последней точке этой последовательности.

def align_errors(errors, data_length):

    result = np.full(data_length, np.nan)

    result[TIME_STEPS - 1:] = errors

    return result


cnn_scores = align_errors(
    cnn_test_error, len(df_test)
)

lstm_scores = align_errors(
    lstm_test_error, len(df_test)
)

# Первые TIME_STEPS - 1 точек не имеют оценки.

valid = np.isfinite(cnn_scores) & np.isfinite(lstm_scores)

# ============================================================
# 11. ОЦЕНКА ТОЧНОСТИ
# ============================================================

def evaluate_model(name, scores, threshold):

    predictions = (scores[valid] > threshold).astype(int)
    actual = y_true[valid]

    accuracy = accuracy_score(actual, predictions)
    precision = precision_score(
        actual, predictions, zero_division=0
    )
    recall = recall_score(
        actual, predictions, zero_division=0
    )
    f1 = f1_score(
        actual, predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        actual, predictions, labels=[0, 1]
    ).ravel()

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nConfusion matrix:")
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


cnn_results = evaluate_model(
    "CNN AUTOENCODER",
    cnn_scores,
    cnn_threshold
)

lstm_results = evaluate_model(
    "LSTM AUTOENCODER",
    lstm_scores,
    lstm_threshold
)

# ============================================================
# 12. СРАВНЕНИЕ РЕЗУЛЬТАТОВ
# ============================================================

results = pd.DataFrame([
    cnn_results,
    lstm_results
])

print("\nFINAL COMPARISON:")
print(results.to_string(index=False))

results.to_csv(
    "model_comparison.csv",
    index=False
)

# ============================================================
# 13. ГРАФИКИ ОБУЧЕНИЯ
# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(
    cnn_history.history["loss"],
    label="CNN Train"
)

plt.plot(
    cnn_history.history["val_loss"],
    label="CNN Validation"
)

plt.plot(
    lstm_history.history["loss"],
    label="LSTM Train"
)

plt.plot(
    lstm_history.history["val_loss"],
    label="LSTM Validation"
)

plt.title("Training and validation loss")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.legend()
plt.grid()
plt.savefig("01_training_comparison.png")
plt.show()

# ============================================================
# 14. СРАВНЕНИЕ МЕТРИК
# ============================================================

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

results.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(12, 6),
    ylim=(0, 1),
    rot=0
)

plt.title("CNN vs LSTM: Performance comparison")
plt.ylabel("Score")
plt.xlabel("Model")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("02_metrics_comparison.png")
plt.show()

# ============================================================
# 15. СРАВНЕНИЕ ОШИБОК ВОССТАНОВЛЕНИЯ
# ============================================================

plt.figure(figsize=(14, 5))

plt.plot(
    df_test.index,
    cnn_scores,
    label="CNN reconstruction error"
)

plt.plot(
    df_test.index,
    lstm_scores,
    label="LSTM reconstruction error"
)

plt.axhline(
    cnn_threshold,
    linestyle="--",
    label="CNN threshold"
)

plt.axhline(
    lstm_threshold,
    linestyle="--",
    label="LSTM threshold"
)

plt.title("Reconstruction error comparison")
plt.xlabel("Timestamp")
plt.ylabel("MAE")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("03_reconstruction_errors.png")
plt.show()

# ============================================================
# 16. ВИЗУАЛИЗАЦИЯ ОБНАРУЖЕННЫХ АНОМАЛИЙ
# ============================================================

cnn_anomalies = cnn_scores > cnn_threshold
lstm_anomalies = lstm_scores > lstm_threshold

plt.figure(figsize=(15, 6))

plt.plot(
    df_test.index,
    df_test["value"],
    label="Original data"
)

plt.scatter(
    df_test.index[cnn_anomalies],
    df_test["value"][cnn_anomalies],
    color="red",
    s=15,
    label="CNN anomalies"
)

plt.scatter(
    df_test.index[lstm_anomalies],
    df_test["value"][lstm_anomalies],
    color="orange",
    s=15,
    label="LSTM anomalies"
)

plt.title("Detected anomalies: CNN vs LSTM")
plt.xlabel("Timestamp")
plt.ylabel("Value")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("04_detected_anomalies.png")
plt.show()

print("\nComparison completed successfully!")
print("Results saved to model_comparison.csv")
