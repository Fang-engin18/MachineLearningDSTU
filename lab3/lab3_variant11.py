
r"""
Лабораторная работа 3...

Структура:
    lab3/
        input/Lab3_Dataset.xlsx
        output/                 # создаётся автоматически
        lab3_variant11.py

Установка:
    pip install pandas openpyxl numpy matplotlib seaborn scipy scikit-learn tensorflow

Запуск из папки MachineLearning:
    python .\lab3\lab3_variant11.py

В Excel:
    строка 1 — номера вариантов;
    строка 2 — названия столбцов;
    данные начинаются со строки 3;
    каждый вариант занимает 6 столбцов: a, b, c, d, e, y.
"""

from pathlib import Path
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.optimize import curve_fit
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import (
    RandomForestRegressor,
    BaggingRegressor,
    GradientBoostingRegressor
)
from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------- НАСТРОЙКИ --------------------------------------

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "input" / "Lab3_Dataset.xlsx"
OUTPUT_DIR = BASE_DIR / "output"

VARIANT_NUMBER = 11
FEATURE_COLUMNS = ["a", "b", "c", "d", "e"]
TARGET_COLUMN = "y"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
RANDOM_STATE = 42
EPOCHS = 100
BATCH_SIZE = 32
LOOKBACK = 1
FORECAST_HORIZON = 7

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
np.random.seed(RANDOM_STATE)


# --------------------------- ЗАГРУЗКА ДАННЫХ -------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Не найден файл: {INPUT_FILE}\n"
        "Проверь, что Lab3_Dataset.xlsx находится в папке lab3\\input."
    )

raw_df = pd.read_excel(INPUT_FILE, header=None)

columns_per_variant = 6
start_col = (VARIANT_NUMBER - 1) * columns_per_variant
end_col = start_col + columns_per_variant

if raw_df.shape[1] < end_col:
    raise ValueError(
        f"В Excel найдено только {raw_df.shape[1]} столбцов, "
        f"а для варианта {VARIANT_NUMBER} нужны столбцы до {end_col}."
    )

df = raw_df.iloc[2:, start_col:end_col].copy()
df.columns = raw_df.iloc[1, start_col:end_col].astype(str).str.strip()
df = df.apply(pd.to_numeric, errors="coerce")
df = df.dropna(how="all").reset_index(drop=True)

if TARGET_COLUMN not in df.columns:
    raise ValueError(f"Не найден столбец y. Найдены: {list(df.columns)}")

missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
if missing_features:
    raise ValueError(f"Не найдены признаки: {missing_features}. Найдены: {list(df.columns)}")

X_all = df[FEATURE_COLUMNS].to_numpy(dtype=float)
y_all = df[TARGET_COLUMN].to_numpy(dtype=float)

valid_mask = np.isfinite(X_all).all(axis=1) & np.isfinite(y_all)
X_all = X_all[valid_mask]
y_all = y_all[valid_mask]

data = pd.DataFrame(X_all, columns=FEATURE_COLUMNS)
data[TARGET_COLUMN] = y_all

n_samples = len(data)
if n_samples < 50:
    raise ValueError(f"Слишком мало корректных строк: {n_samples}")

print("Вариант:", VARIANT_NUMBER)
print("Признаки:", FEATURE_COLUMNS)
print("Целевая переменная:", TARGET_COLUMN)
print("Количество строк:", n_samples)
print("\nПервые пять строк:")
print(data.head())


# --------------------------- РАЗДЕЛЕНИЕ ДАННЫХ -----------------------------

train_end = int(n_samples * TRAIN_RATIO)
val_end = int(n_samples * (TRAIN_RATIO + VAL_RATIO))

X_train = X_all[:train_end]
y_train = y_all[:train_end]

X_val = X_all[train_end:val_end]
y_val = y_all[train_end:val_end]

X_test = X_all[val_end:]
y_test = y_all[val_end:]

# Масштабировщики обучаются ТОЛЬКО на train, чтобы не было утечки данных.
x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_train_s = x_scaler.fit_transform(X_train)
X_val_s = x_scaler.transform(X_val)
X_test_s = x_scaler.transform(X_test)

y_train_s = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
y_val_s = y_scaler.transform(y_val.reshape(-1, 1)).ravel()
y_test_s = y_scaler.transform(y_test.reshape(-1, 1)).ravel()

print("\nРазделение данных:")
print(f"Train: {len(y_train)} ({len(y_train)/n_samples:.0%})")
print(f"Validation: {len(y_val)} ({len(y_val)/n_samples:.0%})")
print(f"Test: {len(y_test)} ({len(y_test)/n_samples:.0%})")


# --------------------------- ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ -----------------------

results = []
predictions = {}


def safe_name(value):
    return "".join(ch if ch.isalnum() else "_" for ch in str(value))[:75]


def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    if len(y_true) > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        corr = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        corr = np.nan
    return mae, mse, corr


def save_metrics(name, scaling, y_true, y_pred, category="Одиночная модель"):
    mae, mse, corr = regression_metrics(y_true, y_pred)
    results.append({
        "Метод": name,
        "Масштабирование": scaling,
        "Категория": category,
        "MAE": mae,
        "MSE": mse,
        "Корреляция": corr
    })
    predictions[f"{name} | {scaling}"] = np.asarray(y_pred).ravel()
    return mae, mse, corr


def save_prediction_plots(name, y_true, y_pred, prefix):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    err = y_true - y_pred

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(y_true, label="Реальные значения", linewidth=1.5)
    ax.plot(y_pred, label="Прогноз", linewidth=1.3)
    ax.set_title(f"{name}: реальные значения и прогноз")
    ax.set_xlabel("Номер наблюдения")
    ax.set_ylabel("y")
    ax.grid(True, alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{prefix}_prediction.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(err, color="tab:red", label="Ошибка: y - прогноз")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(f"{name}: ошибка прогноза")
    ax.set_xlabel("Номер наблюдения")
    ax.set_ylabel("Ошибка")
    ax.grid(True, alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{prefix}_error.png", dpi=150)
    plt.close(fig)


def fit_evaluate_model(name, estimator, scaling, category):
    if scaling == "Да":
        model = clone(estimator)
        model.fit(X_train_s, y_train_s)
        pred_s = model.predict(X_test_s)
        pred = y_scaler.inverse_transform(
            np.asarray(pred_s).reshape(-1, 1)
        ).ravel()
    else:
        model = clone(estimator)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

    save_metrics(name, scaling, y_test, pred, category)
    suffix = "scaled" if scaling == "Да" else "raw"
    save_prediction_plots(
        name, y_test, pred, f"{safe_name(name)}_{suffix}"
    )
    return model, pred


# --------------------------- 1. ПРЕДОБРАБОТКА -------------------------------

# 1.1 График признаков и целевой переменной.
fig, ax = plt.subplots(figsize=(15, 6))
for col in FEATURE_COLUMNS + [TARGET_COLUMN]:
    values = data[col].to_numpy(dtype=float)
    denom = np.ptp(values)
    normalized = (values - np.min(values)) / denom if denom else values * 0
    ax.plot(normalized, label=col, linewidth=1)
ax.set_title("Признаки и целевая переменная (нормировка для отображения)")
ax.set_xlabel("Временной шаг")
ax.set_ylabel("Нормированное значение")
ax.legend(ncol=3)
ax.grid(True, alpha=.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "01_all_features_and_target.png", dpi=150)
plt.close(fig)

# 1.2 Информация о разбиении и масштабировании.
split_info = pd.DataFrame({
    "Выборка": ["train", "validation", "test"],
    "Количество": [len(y_train), len(y_val), len(y_test)],
    "Доля от общего числа": [
        len(y_train) / n_samples,
        len(y_val) / n_samples,
        len(y_test) / n_samples
    ]
})
split_info.to_excel(OUTPUT_DIR / "split_information.xlsx", index=False)

with open(OUTPUT_DIR / "scalers_parameters.json", "w", encoding="utf-8") as f:
    json.dump({
        "features": FEATURE_COLUMNS,
        "x_mean_train": x_scaler.mean_.tolist(),
        "x_scale_train": x_scaler.scale_.tolist(),
        "y_mean_train": float(y_scaler.mean_[0]),
        "y_scale_train": float(y_scaler.scale_[0]),
        "split": {
            "train": train_end,
            "validation_end": val_end,
            "total": n_samples
        }
    }, f, ensure_ascii=False, indent=2)

# 1.3 Корреляционная матрица.
corr_matrix = data[FEATURE_COLUMNS + [TARGET_COLUMN]].corr(method="pearson")
corr_matrix.to_excel(OUTPUT_DIR / "correlation_matrix.xlsx")

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr_matrix, annot=True, fmt=".2f",
            cmap="coolwarm", center=0, ax=ax)
ax.set_title("Матрица корреляций")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "02_correlation_matrix.png", dpi=150)
plt.close(fig)

# 1.4 Парная линейная регрессия по наиболее коррелирующему признаку.
best_feature = corr_matrix[TARGET_COLUMN].drop(TARGET_COLUMN).abs().idxmax()
best_feature_index = FEATURE_COLUMNS.index(best_feature)

pair_model = LinearRegression().fit(
    X_train[:, [best_feature_index]], y_train
)
pair_pred = pair_model.predict(X_test[:, [best_feature_index]])

save_metrics(
    f"Парная линейная регрессия ({best_feature})",
    "Нет", y_test, pair_pred, "Базовая регрессия"
)
save_prediction_plots(
    f"Парная линейная регрессия ({best_feature})",
    y_test, pair_pred, "03_pair_linear"
)

fig, ax = plt.subplots(figsize=(12, 5))
ax.scatter(
    X_test[:, best_feature_index], y_test,
    s=18, alpha=.6, label="Исходные данные test"
)
order = np.argsort(X_test[:, best_feature_index])
ax.plot(
    X_test[order, best_feature_index], pair_pred[order],
    color="red", linewidth=2, label="Линейная аппроксимация"
)
ax.set_xlabel(best_feature)
ax.set_ylabel("y")
ax.set_title(f"Парная линейная регрессия по признаку {best_feature}")
ax.grid(True, alpha=.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "03_pair_linear_fit.png", dpi=150)
plt.close(fig)

# 1.5 Множественная линейная регрессия.
for scaling in ["Нет", "Да"]:
    fit_evaluate_model(
        "Множественная линейная регрессия",
        LinearRegression(), scaling, "Базовая регрессия"
    )

# 1.6 Нелинейная квадратичная регрессия через curve_fit.
def nonlinear_function(xdata, *params):
    xdata = np.asarray(xdata)
    p = np.asarray(params)
    return (
        p[0]
        + np.sum(xdata * p[1:6, None], axis=0)
        + np.sum((xdata ** 2) * p[6:11, None], axis=0)
    )


p0 = np.zeros(1 + 2 * X_train.shape[1])
popt, _ = curve_fit(
    nonlinear_function, X_train.T, y_train,
    p0=p0, maxfev=50000
)
nonlinear_pred = nonlinear_function(X_test.T, *popt)

save_metrics(
    "Нелинейная регрессия curve_fit",
    "Нет", y_test, nonlinear_pred, "Базовая регрессия"
)
save_prediction_plots(
    "Нелинейная регрессия curve_fit",
    y_test, nonlinear_pred, "04_curve_fit"
)

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(y_test, label="Исходные данные", color="black")
ax.plot(nonlinear_pred, label="Нелинейная аппроксимация", color="red")
ax.set_title("Нелинейная регрессия curve_fit: test")
ax.set_xlabel("Номер наблюдения")
ax.set_ylabel("y")
ax.grid(True, alpha=.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "04_curve_fit_fit.png", dpi=150)
plt.close(fig)


# --------------------------- 2–3. ML И АНСАМБЛИ -----------------------------

model_candidates = {
    "KNN": [
        KNeighborsRegressor(n_neighbors=k, weights=w, p=p)
        for k in [3, 5, 7, 9, 13]
        for w in ["uniform", "distance"]
        for p in [1, 2]
    ],
    "SVM (SVR)": [
        SVR(kernel="rbf", C=c, epsilon=e, gamma=g)
        for c in [1, 10, 50]
        for e in [0.01, 0.1]
        for g in ["scale", "auto"]
    ],
    "Decision Tree": [
        DecisionTreeRegressor(
            max_depth=d, min_samples_leaf=leaf,
            random_state=RANDOM_STATE
        )
        for d in [2, 3, 5, 8, None]
        for leaf in [1, 3, 5]
    ],
    "Random Forest": [
        RandomForestRegressor(
            n_estimators=150, max_depth=d, min_samples_leaf=leaf,
            max_features=mf, random_state=RANDOM_STATE, n_jobs=-1
        )
        for d in [None, 5, 10]
        for leaf in [1, 3]
        for mf in [1.0, "sqrt"]
    ],
    "Bagging": [
        BaggingRegressor(
            estimator=DecisionTreeRegressor(
                max_depth=d, min_samples_leaf=leaf,
                random_state=RANDOM_STATE
            ),
            n_estimators=80, max_samples=frac,
            random_state=RANDOM_STATE, n_jobs=-1
        )
        for d in [None, 5, 10]
        for leaf in [1, 3]
        for frac in [0.7, 1.0]
    ],
    "Gradient Boosting": [
        GradientBoostingRegressor(
            n_estimators=n_est, learning_rate=lr,
            max_depth=depth, loss="huber",
            random_state=RANDOM_STATE
        )
        for n_est in [100, 200]
        for lr in [0.03, 0.07]
        for depth in [2, 3]
    ]
}

best_estimators = {}
best_params_report = []

for model_name, candidates in model_candidates.items():
    for scaling in ["Нет", "Да"]:
        if scaling == "Да":
            xa, xb, ya, yb = X_train_s, X_val_s, y_train_s, y_val_s
        else:
            xa, xb, ya, yb = X_train, X_val, y_train, y_val

        best_score = np.inf
        best_estimator = None

        for candidate in candidates:
            candidate.fit(xa, ya)
            pred_val = candidate.predict(xb)
            score = mean_squared_error(yb, pred_val)
            if score < best_score:
                best_score = score
                best_estimator = clone(candidate)

        best_estimator.fit(xa, ya)
        best_estimators[(model_name, scaling)] = best_estimator

        best_params_report.append({
            "Метод": model_name,
            "Масштабирование": scaling,
            "MSE на validation": best_score,
            "Параметры": str(best_estimator.get_params())
        })

        pred_test = best_estimator.predict(
            X_test_s if scaling == "Да" else X_test
        )
        if scaling == "Да":
            pred_test = y_scaler.inverse_transform(
                np.asarray(pred_test).reshape(-1, 1)
            ).ravel()

        category = (
            "Ансамбль"
            if model_name in ["Random Forest", "Bagging", "Gradient Boosting"]
            else "Одиночная модель"
        )
        save_metrics(model_name, scaling, y_test, pred_test, category)
        suffix = "scaled" if scaling == "Да" else "raw"
        save_prediction_plots(
            model_name, y_test, pred_test,
            f"{safe_name(model_name)}_{suffix}"
        )

pd.DataFrame(best_params_report).to_excel(
    OUTPUT_DIR / "best_hyperparameters.xlsx", index=False
)

# Визуализация дерева решений.
tree_model = best_estimators[("Decision Tree", "Нет")]
fig, ax = plt.subplots(figsize=(22, 11))
plot_tree(
    tree_model, feature_names=FEATURE_COLUMNS,
    filled=True, rounded=True, max_depth=4, fontsize=7, ax=ax
)
ax.set_title("Дерево решений (показаны первые 4 уровня)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "05_decision_tree.png", dpi=150)
plt.close(fig)

# Одно дерево из Random Forest и Bagging.
for model_name in ["Random Forest", "Bagging"]:
    model = best_estimators[(model_name, "Нет")]
    estimator = model.estimators_[0]
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        estimator, feature_names=FEATURE_COLUMNS,
        filled=True, rounded=True, max_depth=3, fontsize=7, ax=ax
    )
    ax.set_title(f"{model_name}: первое базовое дерево")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / f"05_{safe_name(model_name)}_tree.png", dpi=150
    )
    plt.close(fig)


# --------------------------- 4. НЕЙРОННЫЕ СЕТИ -----------------------------

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError as exc:
    raise ImportError(
        "Для нейросетевой части установите TensorFlow:\n"
        "pip install tensorflow"
    ) from exc

tf.keras.utils.set_random_seed(RANDOM_STATE)


def build_nn(kind, input_shape, output_size):
    inp = keras.Input(shape=input_shape)
    x = layers.Flatten()(inp)

    if kind == "Perceptron":
        # Линейный выход обязателен для регрессии: y может быть отрицательной.
        out = layers.Dense(output_size, activation="linear")(x)
    elif kind == "MLP":
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dense(32, activation="relu")(x)
        out = layers.Dense(output_size, activation="linear")(x)
    else:
        x = layers.Dense(128, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.15)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dense(32, activation="relu")(x)
        out = layers.Dense(output_size, activation="linear")(x)

    model = keras.Model(inp, out)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )
    return model


def plot_training(history, model_name, horizon, scaling):
    hist = history.history
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist["loss"], label="Train loss")
    ax.plot(hist["val_loss"], label="Validation loss")
    ax.set_title(f"{model_name}, горизонт {horizon}: loss")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("MSE")
    ax.grid(True, alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / f"06_{safe_name(model_name)}_h{horizon}_{scaling}_loss.png",
        dpi=150
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hist["mae"], label="Train MAE")
    ax.plot(hist["val_mae"], label="Validation MAE")
    ax.set_title(f"{model_name}, горизонт {horizon}: MAE")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("MAE")
    ax.grid(True, alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / f"06_{safe_name(model_name)}_h{horizon}_{scaling}_mae.png",
        dpi=150
    )
    plt.close(fig)


def make_segment_windows(X_source, y_source, target_start, target_end, horizon):
    """
    Формирует окна: признаки до момента t-1 -> y[t:t+horizon].
    Все целевые значения остаются внутри указанного сегмента.
    """
    xs, ys = [], []
    for target_idx in range(target_start, target_end - horizon + 1):
        input_end = target_idx - 1
        input_start = input_end - LOOKBACK + 1
        if input_start < 0:
            continue
        xs.append(X_source[input_start:input_end + 1])
        ys.append(y_source[target_idx:target_idx + horizon])
    return np.asarray(xs), np.asarray(ys)


nn_summary = []

for horizon in [1, FORECAST_HORIZON]:
    for scaling in ["Нет", "Да"]:
        if scaling == "Да":
            X_source = x_scaler.transform(X_all)
            y_source = y_scaler.transform(y_all.reshape(-1, 1)).ravel()
        else:
            X_source = X_all
            y_source = y_all

        # Прогнозируем y(t+1...) по признакам, доступным до y(t).
        Xtr, ytr = make_segment_windows(
            X_source, y_source, 1, train_end + 1, horizon
        )
        Xva, yva = make_segment_windows(
            X_source, y_source, train_end + 1, val_end + 1, horizon
        )
        Xte, yte = make_segment_windows(
            X_source, y_source, val_end + 1, n_samples, horizon
        )

        if min(len(Xtr), len(Xva), len(Xte)) == 0:
            print(
                f"Недостаточно окон для нейросетей: "
                f"horizon={horizon}, scaling={scaling}"
            )
            continue

        for nn_name, model_kind in [
            ("Линейный персептрон", "Perceptron"),
            ("Многослойный персептрон", "MLP"),
            ("Глубокая нейронная сеть", "Deep")
        ]:
            model = build_nn(
                model_kind, (LOOKBACK, Xtr.shape[2]), horizon
            )
            early_stop = keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=12,
                restore_best_weights=True
            )
            history = model.fit(
                Xtr, ytr,
                validation_data=(Xva, yva),
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                verbose=0,
                callbacks=[early_stop]
            )
            plot_training(history, nn_name, horizon, scaling)

            pred = model.predict(Xte, verbose=0).reshape(-1)
            true = yte.reshape(-1)

            if scaling == "Да":
                pred = y_scaler.inverse_transform(
                    pred.reshape(-1, 1)
                ).ravel()
                true = y_scaler.inverse_transform(
                    true.reshape(-1, 1)
                ).ravel()

            tag = f"{nn_name} (горизонт {horizon})"
            save_metrics(tag, scaling, true, pred, "Нейронная сеть")
            suffix = "scaled" if scaling == "Да" else "raw"
            save_prediction_plots(
                tag, true, pred,
                f"{safe_name(tag)}_{suffix}"
            )

            nn_summary.append({
                "Модель": nn_name,
                "Горизонт": horizon,
                "Масштабирование": scaling,
                "Параметров": model.count_params(),
                "Эпох обучено": len(history.history["loss"]),
                "Лучшая val_loss": float(np.min(history.history["val_loss"]))
            })

            with open(
                OUTPUT_DIR /
                f"{safe_name(nn_name)}_h{horizon}_{scaling}_summary.txt",
                "w", encoding="utf-8"
            ) as f:
                model.summary(print_fn=lambda line: f.write(line + "\n"))

pd.DataFrame(nn_summary).to_excel(
    OUTPUT_DIR / "neural_networks_parameters.xlsx", index=False
)


# --------------------------- 5. СРАВНЕНИЕ И ИТОГИ ---------------------------

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    ["MAE", "MSE"], ascending=True
).reset_index(drop=True)

pivot_mae = results_df.pivot_table(
    index="Метод", columns="Масштабирование",
    values="MAE", aggfunc="first"
)
pivot_mse = results_df.pivot_table(
    index="Метод", columns="Масштабирование",
    values="MSE", aggfunc="first"
)
pivot_corr = results_df.pivot_table(
    index="Метод", columns="Масштабирование",
    values="Корреляция", aggfunc="first"
)

with pd.ExcelWriter(
    OUTPUT_DIR / "results_Comparison.xlsx", engine="openpyxl"
) as writer:
    results_df.to_excel(writer, sheet_name="Все результаты", index=False)
    pivot_mae.to_excel(writer, sheet_name="Сравнение MAE")
    pivot_mse.to_excel(writer, sheet_name="Сравнение MSE")
    pivot_corr.to_excel(writer, sheet_name="Сравнение корреляции")

# График сравнения MAE.
fig, ax = plt.subplots(figsize=(15, 7))
sns.barplot(
    data=results_df, x="MAE", y="Метод",
    hue="Масштабирование", ax=ax
)
ax.set_title("Сравнение методов по MAE на тестовой выборке")
ax.grid(True, axis="x", alpha=.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "07_methods_comparison_MAE.png", dpi=150)
plt.close(fig)

# График сравнения MSE.
fig, ax = plt.subplots(figsize=(15, 7))
sns.barplot(
    data=results_df, x="MSE", y="Метод",
    hue="Масштабирование", ax=ax
)
ax.set_title("Сравнение методов по MSE на тестовой выборке")
ax.grid(True, axis="x", alpha=.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "08_methods_comparison_MSE.png", dpi=150)
plt.close(fig)

valid_results = results_df.dropna(subset=["MAE", "MSE"])
best = valid_results.loc[valid_results["MAE"].idxmin()]
worst = valid_results.loc[valid_results["MAE"].idxmax()]

with open(OUTPUT_DIR / "interpretation.txt", "w", encoding="utf-8") as f:
    f.write("ИНТЕРПРЕТАЦИЯ РЕЗУЛЬТАТОВ\n")
    f.write("=========================\n\n")
    f.write(
        f"Лучший метод по MAE: {best['Метод']} "
        f"(масштабирование: {best['Масштабирование']}).\n"
    )
    f.write(
        f"MAE = {best['MAE']:.6f}; MSE = {best['MSE']:.6f}; "
        f"корреляция = {best['Корреляция']:.6f}.\n\n"
    )
    f.write(
        f"Худший метод по MAE: {worst['Метод']} "
        f"(масштабирование: {worst['Масштабирование']}).\n"
    )
    f.write(
        f"MAE = {worst['MAE']:.6f}; MSE = {worst['MSE']:.6f}; "
        f"корреляция = {worst['Корреляция']:.6f}.\n\n"
    )
    f.write(
        "MAE характеризует среднюю абсолютную ошибку прогноза. "
        "MSE сильнее штрафует крупные ошибки. Корреляция показывает "
        "согласованность изменения прогнозов и реальных значений, "
        "но сама по себе не гарантирует малую ошибку.\n\n"
    )
    f.write(
        "Масштабирование обычно особенно важно для KNN, SVR и нейросетей. "
        "Для деревьев решений и ансамблей деревьев оно обычно менее существенно.\n\n"
    )
    f.write(
        "Причины различий следует связать с характером временного ряда, "
        "нелинейностью зависимости, чувствительностью алгоритма к масштабу "
        "признаков и склонностью модели к переобучению. Перед окончательным "
        "выводом необходимо проверить графики прогнозов и ошибок."
    )

with open(OUTPUT_DIR / "run_information.txt", "w", encoding="utf-8") as f:
    f.write(f"Файл: {INPUT_FILE.name}\n")
    f.write(f"Вариант: {VARIANT_NUMBER}\n")
    f.write(f"Строк после очистки: {n_samples}\n")
    f.write(f"Признаки: {', '.join(FEATURE_COLUMNS)}\n")
    f.write(f"Целевая переменная: {TARGET_COLUMN}\n")
    f.write("Прогноз: X(t) -> y(t+1)\n")
    f.write(
        f"Разбиение: train={len(y_train)}, "
        f"validation={len(y_val)}, test={len(y_test)}\n"
    )
    f.write(f"Наиболее коррелирующий признак: {best_feature}\n")

print("\nГОТОВО! Все результаты сохранены в:", OUTPUT_DIR)
print("\nЛучшие результаты по MAE:")
print(results_df.head(10).to_string(index=False))
print("\nОсновные файлы:")
print("- results_Comparison.xlsx")
print("- correlation_matrix.xlsx и 02_correlation_matrix.png")
print("- графики прогнозов и ошибок моделей")
print("- графики кривых обучения нейросетей")
print("- neural_networks_parameters.xlsx")
print("- best_hyperparameters.xlsx")
print("- interpretation.txt")
