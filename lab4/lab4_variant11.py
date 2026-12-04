"""CIFAR-100, вариант 11.

Зависимости: numpy, matplotlib, scikit-learn, torch.
Запуск из lab4: python lab4_variant11.py.
"""
import argparse
import copy
import csv
import json
import os
import pickle
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from sklearn.ensemble import BaggingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, hamming_loss,
                             multilabel_confusion_matrix, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "input" / "cifar-100-python"
OUT = ROOT / "output"
SEED = 42
SCENES = ("forest", "mountain", "plain")
FINE = ("can", "rocket")
COARSE = ("food_containers", "vehicles_2")
LABELS = (COARSE[0], FINE[0], COARSE[1], FINE[1])
CNN = ("CNN-1", "CNN-3", "CNN-Pool-BN")
TITLES = {
    "binary": "Бинарная классификация",
    "categorical": "Многоклассовая классификация · целые метки",
    "one_hot": "Многоклассовая классификация · one-hot",
    "multilabel": "Многометочная классификация",
}


def load(name):
    with (DATA / name).open("rb") as file:
        return pickle.load(file, encoding="latin1")


def prepare(task, data, meta):
    x = data["data"].reshape(-1, 3, 32, 32)
    fine = np.asarray(data["fine_labels"])
    coarse = np.asarray(data["coarse_labels"])
    if task == "binary":
        labels = ("остальные", "природные сцены")
        target = meta["coarse_label_names"].index("large_natural_outdoor_scenes")
        return x, (coarse == target).astype(np.int64), np.arange(len(coarse)), labels
    classes = FINE if task == "multilabel" else SCENES
    ids = [meta["fine_label_names"].index(label) for label in classes]
    idx = np.flatnonzero(np.isin(fine, ids))
    bits = (fine[idx, None] == ids).astype(np.int64)
    labels = classes
    if task == "multilabel":
        coarse_ids = [meta["coarse_label_names"].index(label) for label in COARSE]
        coarse_bits = (coarse[idx, None] == coarse_ids).astype(np.int64)
        assert np.array_equal(bits, coarse_bits)
        bits = np.column_stack((coarse_bits[:, 0], bits[:, 0], coarse_bits[:, 1], bits[:, 1]))
        labels = ("контейнер + can", "транспорт + rocket", "другой набор")
    if task == "categorical":
        bits = bits.argmax(axis=1)
    return x[idx], bits, idx, labels


def features(images):
    """Цветовые моменты блоков 8×8 и гистограммы направлений градиента."""
    parts = []
    for batch in np.array_split(images, (len(images) + 511) // 512):
        rgb = batch.astype(np.float32) / 255
        blocks = rgb.reshape(-1, 3, 4, 8, 4, 8)
        mean = blocks.mean(axis=(3, 5))
        std = np.sqrt(np.maximum((blocks ** 2).mean(axis=(3, 5)) - mean ** 2, 0))
        gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        gx = np.gradient(gray, axis=2)
        gy = np.gradient(gray, axis=1)
        magnitude = np.hypot(gx, gy)
        angle = (np.arctan2(gy, gx) % np.pi) * (8 / np.pi)
        lower = np.floor(angle).astype(np.int32)
        fraction = angle - lower
        n = len(batch)
        cells = np.arange(32)[:, None] // 8 * 4 + np.arange(32) // 8
        offset = 8 * (np.arange(n)[:, None, None] * 16 + cells)
        hist = np.bincount((offset + lower % 8).ravel(),
                           (magnitude * (1 - fraction)).ravel(), minlength=n * 128)
        hist += np.bincount((offset + (lower + 1) % 8).ravel(),
                            (magnitude * fraction).ravel(), minlength=n * 128)
        hist = hist.reshape(n, 16, 8)
        hist /= np.sqrt((hist ** 2).sum(axis=2, keepdims=True) + 1e-6)
        parts.append(np.column_stack((mean.reshape(n, -1), std.reshape(n, -1),
                                      hist.reshape(n, -1))).astype(np.float32))
    return np.concatenate(parts)


def methods(task):
    return [
        ("KNN", KNeighborsClassifier, {"weights": "distance"}, {"n_neighbors": [5, 15, 35]}),
        ("SVM", LinearSVC, {"class_weight": "balanced" if task == "binary" else None,
                            "dual": False, "random_state": SEED}, {"C": [0.01, 0.1, 1.0]}),
        ("Decision Tree", DecisionTreeClassifier, {"min_samples_leaf": 4, "random_state": SEED},
         {"max_depth": [6, 12, 24]}),
        ("Random Forest", RandomForestClassifier,
         {"n_estimators": 48, "n_jobs": 4, "random_state": SEED, "min_samples_leaf": 2},
         {"max_depth": [10, 20, None]}),
        ("Bagging", BaggingClassifier,
         {"n_estimators": 18, "max_samples": 0.7, "n_jobs": 4, "random_state": SEED},
         {"depth": [8, 14, None]}),
        ("Gradient Boosting", HistGradientBoostingClassifier,
         {"max_iter": 90, "early_stopping": False, "learning_rate": 0.1, "random_state": SEED},
         {"max_leaf_nodes": [15, 31, 63]}),
    ]


def threshold_for(y, score):
    p, r, thresholds = precision_recall_curve(y, score)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(thresholds[f1.argmax()])


def metrics(task, y, prediction):
    if task == "one_hot":
        y, prediction = y.argmax(axis=1), prediction.argmax(axis=1)
    average = "binary" if task == "binary" else "macro"
    return dict(accuracy=accuracy_score(y, prediction),
                f1=f1_score(y, prediction, average=average, zero_division=0),
                precision=precision_score(y, prediction, average=average, zero_division=0),
                recall=recall_score(y, prediction, average=average, zero_division=0),
                hamming_loss=hamming_loss(y, prediction) if task == "multilabel" else "")


def decode(task, scores, threshold):
    if task == "binary":
        return (scores >= threshold).astype(np.int64)
    if task == "one_hot":
        return np.eye(3, dtype=np.int64)[scores.argmax(axis=1)]
    if task == "multilabel":
        return (scores >= threshold).astype(np.int64)
    return scores


def get_scores(task, name, model, x):
    if task == "categorical":
        return model.predict(x)
    if name == "SVM":
        return model.decision_function(x)
    scores = model.predict_proba(x)
    return scores[:, 1] if task == "binary" else scores


def classical(task, x_train, x_val, x_test, y_train, y_val, tuning):
    for name, estimator, fixed, grid in methods(task):
        best_f1 = -1
        for params in ParameterGrid(grid):
            if name == "Bagging":
                tree = DecisionTreeClassifier(max_depth=params["depth"], min_samples_leaf=4, max_features=0.6)
                model = estimator(estimator=tree, **fixed)
            else:
                model = estimator(**fixed, **params)
            if task in ("one_hot", "multilabel"):
                model = OneVsRestClassifier(model)
            model.fit(x_train, y_train)
            scores = get_scores(task, name, model, x_val)
            cut = threshold_for(y_val, scores) if task == "binary" else (0.0 if name == "SVM" else 0.5)
            val = metrics(task, y_val, decode(task, scores, cut))
            config = json.dumps(params)
            tuning.append(dict(task=task, method=name, parameters=config, val_f1=val["f1"],
                               val_accuracy=val["accuracy"], threshold=cut if task in ("binary", "multilabel") else ""))
            if val["f1"] > best_f1:
                best = model, cut, config
                best_f1 = val["f1"]
        model, cut, config = best
        prediction = decode(task, get_scores(task, name, model, x_test), cut)
        print(f"  {name}: val F1={best_f1:.4f}", flush=True)
        yield name, prediction, dict(val_f1=best_f1, parameters=config,
                                     threshold=cut if task in ("binary", "multilabel") else "",
                                     trainable="", epoch="")


def architecture(nn, name, outputs):
    if name == "CNN-1":
        layers = [nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.ReLU(),
                  nn.Flatten(), nn.Linear(24 * 16 * 16, outputs)]
    elif name == "CNN-3":
        layers = [nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
                  nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
                  nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
                  nn.Flatten(), nn.Linear(32 * 4 * 4, outputs)]
    else:
        layers = [nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16),
                  nn.ReLU(), nn.MaxPool2d(2),
                  nn.Conv2d(16, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32),
                  nn.ReLU(), nn.MaxPool2d(2),
                  nn.Conv2d(32, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48),
                  nn.ReLU(), nn.MaxPool2d(2),
                  nn.Flatten(), nn.Dropout(0.2), nn.Linear(48 * 4 * 4, outputs)]
    return nn.Sequential(*layers)


def cnn_prediction(task, logits, cut):
    if task == "binary":
        logits = logits[:, 0]
    elif task == "categorical":
        logits = logits.argmax(axis=1)
    return decode(task, logits, cut)


def neural(task, x_train, x_val, x_test, y_train, y_val, epochs, history):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    outputs = {"binary": 1, "categorical": 3, "one_hot": 3, "multilabel": 4}[task]
    batch_size = 128
    mean = torch.tensor(x_train.mean(axis=(0, 2, 3)) / 255, dtype=torch.float32)
    std = torch.tensor(x_train.std(axis=(0, 2, 3)) / 255, dtype=torch.float32)

    def inputs(x):
        return ((x.float() / 255 - mean[None, :, None, None]) / std[None, :, None, None]
                ).contiguous(memory_format=torch.channels_last)

    def dataset(x, y):
        target = torch.from_numpy(y)
        if task != "categorical":
            target = target.float().reshape(-1, outputs)
        return TensorDataset(torch.from_numpy(x), target)

    validation = DataLoader(dataset(x_val, y_val), batch_size=batch_size)
    train_data = dataset(x_train, y_train)
    test = torch.from_numpy(x_test).split(batch_size)
    loss = nn.CrossEntropyLoss() if task in ("categorical", "one_hot") else nn.BCEWithLogitsLoss()
    for name in CNN:
        torch.manual_seed(SEED)
        model = architecture(nn, name, outputs).to(memory_format=torch.channels_last)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0002)
        train = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                           generator=torch.Generator().manual_seed(SEED))
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        best_f1 = -1
        for epoch in range(1, epochs + 1):
            model.train()
            train_loss = 0.0
            train_logits, train_y = [], []
            for x, y in train:
                flip = torch.rand(len(x)) < 0.5
                x[flip] = x[flip].flip(-1)
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs(x))
                value = loss(logits, y)
                value.backward()
                optimizer.step()
                train_loss += value.item() * len(x)
                train_logits.append(logits.detach().numpy())
                train_y.append(y.numpy())
            schedule.step()

            model.eval()
            val_loss = 0.0
            val_logits = []
            with torch.inference_mode():
                for x, y in validation:
                    logits = model(inputs(x))
                    val_loss += loss(logits, y).item() * len(x)
                    val_logits.append(logits.numpy())
            val_logits = np.concatenate(val_logits)
            cut = threshold_for(y_val, val_logits[:, 0]) if task == "binary" else 0.0
            val = metrics(task, y_val, cnn_prediction(task, val_logits, cut))
            actual = np.concatenate(train_y)
            if task == "binary":
                actual = actual.ravel()
            training = metrics(task, actual, cnn_prediction(task, np.concatenate(train_logits), cut))
            history.append(dict(task=task, method=name, epoch=epoch, trainable=params,
                                train_loss=train_loss / len(train_data), val_loss=val_loss / len(y_val),
                                train_accuracy=training["accuracy"], val_accuracy=val["accuracy"],
                                train_f1=training["f1"], val_f1=val["f1"],
                                threshold=cut if task in ("binary", "multilabel") else ""))
            if val["f1"] > best_f1:
                best_f1 = val["f1"]
                best_epoch, best_cut = epoch, cut
                best_weights = copy.deepcopy(model.state_dict())
            print(f"  {name} {epoch:2}/{epochs}: val F1={val['f1']:.4f}", flush=True)
        model.load_state_dict(best_weights)
        model.eval()
        with torch.inference_mode():
            logits = np.concatenate([model(inputs(x)).numpy() for x in test])
        yield name, cnn_prediction(task, logits, best_cut), dict(
            val_f1=best_f1, parameters="AdamW", threshold=best_cut if task in ("binary", "multilabel") else "",
            trainable=params, epoch=best_epoch)


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def figure(fig, path):
    fig.savefig(path, dpi=185, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def matrix_plot(ax, matrix, labels, title):
    totals = matrix.sum(axis=1, keepdims=True)
    matrix = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals > 0)
    assert np.allclose(matrix.sum(axis=1), (totals[:, 0] > 0).astype(float))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)

    for (row, column), value in np.ndenumerate(matrix):
        ax.text(column, row, f"{value:.3f}", ha="center", va="center",
                color="white" if value > 0.53 else "#102a44", fontsize=10)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_title(title, fontsize=11, weight="bold")


def pair_codes(y):
    patterns = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
    same = (y[:, None] == patterns).all(axis=2)
    return np.where(same.any(axis=1), same.argmax(axis=1), 2)


def matrix_outputs(task, y, predictions, labels, folder):
    fig, axes = plt.subplots(3, 3, figsize=(11, 9.2), layout="constrained")
    rows = []
    for ax, (method, prediction) in zip(axes.flat, predictions.items(), strict=True):
        actual = y
        axis_labels = labels
        if task == "one_hot":
            actual, prediction = actual.argmax(axis=1), prediction.argmax(axis=1)
        if task == "multilabel":
            matrices = multilabel_confusion_matrix(actual, prediction)
            for label, (tn, fp, fn, tp) in zip(LABELS, matrices.reshape(-1, 4)):
                rows.append(dict(method=method, label=label, tn=tn, fp=fp, fn=fn, tp=tp))
            actual, prediction = pair_codes(actual), pair_codes(prediction)
            axis_labels = ("пара can", "пара rocket", "другая")
        if task == "binary":
            axis_labels = ("остальные", "сцены")
        matrix = confusion_matrix(actual, prediction, labels=np.arange(len(labels)))
        assert matrix.sum() == len(y)
        matrix_plot(ax, matrix, axis_labels, method)
    fig.supxlabel("Предсказанная метка или комбинация")
    fig.supylabel("Истинная метка или комбинация")
    fig.suptitle(TITLES[task] + " — доли по строкам", fontsize=14, weight="bold")
    figure(fig, folder / "confusion_matrices.png")
    if rows:
        table(folder / "label_confusions.csv", rows)
        fig, axes = plt.subplots(9, 4, figsize=(9.7, 16.5), layout="constrained")
        for ax, row in zip(axes.flat, rows, strict=True):
            i = ax.get_subplotspec().rowspan.start
            j = ax.get_subplotspec().colspan.start
            matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
            matrix_plot(ax, matrix, ("0", "1"), LABELS[j] if i == 0 else "")
            if j == 0:
                ax.set_ylabel(row["method"], fontsize=9)
        fig.supxlabel("Прогноз (0/1)")
        fig.supylabel("Факт (0/1)")
        fig.suptitle("Многометочная классификация — доли по строкам для отдельных меток", fontsize=13)
        figure(fig, folder / "label_confusions.png")


def learning_curves(task, history, results, folder):
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), layout="constrained", sharex=True)
    titles = {"loss": "Функция потерь", "accuracy": "Accuracy", "f1": "F1"}
    for row, name in enumerate(CNN):
        best = next(result["epoch"] for result in results if result["method"] == name)
        items = [item for item in history if item["method"] == name]
        epochs = [item["epoch"] for item in items]
        for ax, key in zip(axes[row], titles):
            ax.plot(epochs, [item[f"train_{key}"] for item in items], color="#136ca5", label="Обучение")
            ax.plot(epochs, [item[f"val_{key}"] for item in items], color="#c85a30", label="Валидация")
            ax.axvline(best, color="#566674", lw=1, ls=":", label="Лучшая эпоха")
            ax.grid(alpha=0.22)
            if row == 0:
                ax.set_title(titles[key])
            if row == 2:
                ax.set_xlabel("Эпоха")
        axes[row, 0].set_ylabel(name)
    axes[-1, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle(TITLES[task] + " — кривые обучения", fontsize=14, weight="bold")
    figure(fig, folder / "learning_curves.png")


def sample_images(data, meta):
    images = data["data"].reshape(-1, 3, 32, 32)
    fine = np.asarray(data["fine_labels"])
    classes = ("cloud", *SCENES, "sea", *FINE)
    fig, axes = plt.subplots(2, len(classes), figsize=(9.5, 3.2), layout="constrained")
    for col, label in enumerate(classes):
        label_id = meta["fine_label_names"].index(label)
        for row, idx in enumerate(np.flatnonzero(fine == label_id)[:2]):
            ax = axes[row, col]
            ax.imshow(images[idx].transpose(1, 2, 0), interpolation="nearest")
            ax.set_axis_off()
            if row == 0:
                ax.set_title(label)
    figure(fig, OUT / "sample_images.png")


def predictions_table(task, actual, predictions, indices, folder):
    names = SCENES if task == "one_hot" else LABELS if task == "multilabel" else ("label",)
    columns = {f"{model}_{label}": np.asarray(y).reshape(len(y), -1)[:, column]
               for model, y in {"actual": actual, **predictions}.items()
               for column, label in enumerate(names)}
    rows = [{"test_index": int(idx), **{key: int(y[i]) for key, y in columns.items()}}
            for i, idx in enumerate(indices)]
    table(folder / "test_predictions.csv", rows)


def combined_results():
    paths = [OUT / task / "metrics.csv" for task in TITLES]
    if not all(path.exists() for path in paths):
        return
    results = []
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as file:
            results.extend(csv.DictReader(file, delimiter=";"))
    table(OUT / "metrics.csv", results)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), layout="constrained", sharex=True)
    for ax, (task, title) in zip(axes.flat, TITLES.items()):
        entries = [r for r in results if r["task"] == task]
        positions = np.arange(len(entries))
        ax.barh(positions - 0.17, [float(r["accuracy"]) for r in entries],
                height=0.32, label="Accuracy", color="#136ca5")
        ax.barh(positions + 0.17, [float(r["f1"]) for r in entries],
                height=0.32, label="F1", color="#c85a30")
        ax.set_yticks(positions, [r["method"] for r in entries])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.01)
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)
        ax.set_title(title, fontsize=11)
    axes[0, 0].legend(loc="lower right", fontsize=8)
    figure(fig, OUT / "metric_comparison.png")


def run(task, meta, train_data, test_data, epochs):
    folder = OUT / task
    folder.mkdir(parents=True, exist_ok=True)
    x, y, _, _ = prepare(task, train_data, meta)
    x_test, y_test, idx, labels = prepare(task, test_data, meta)
    strata = y
    if task == "one_hot":
        strata = y.argmax(axis=1)
    if task == "multilabel":
        strata = np.unique(y, axis=0, return_inverse=True)[1]
    train, val = train_test_split(np.arange(len(y)), test_size=0.1,
                                  stratify=strata, random_state=SEED)
    x_train, x_val = x[train], x[val]
    y_train, y_val = y[train], y[val]
    print(f"{task}: {len(train)}/{len(val)}/{len(y_test)}", flush=True)
    scaler = StandardScaler()
    scaled = (scaler.fit_transform(features(x_train)),
              scaler.transform(features(x_val)), scaler.transform(features(x_test)))
    tuning, history, results, predictions = [], [], [], {}

    def record(models):
        for name, prediction, extra in models:
            predictions[name] = prediction
            results.append(dict(task=task, method=name, **metrics(task, y_test, prediction), **extra))

    with threadpool_limits(limits=4):
        record(classical(task, *scaled, y_train, y_val, tuning))
    table(folder / "tuning.csv", tuning)
    record(neural(task, x_train, x_val, x_test, y_train, y_val, epochs, history))
    table(folder / "learning_history.csv", history)
    predictions_table(task, y_test, predictions, idx, folder)
    matrix_outputs(task, y_test, predictions, labels, folder)
    learning_curves(task, history, results, folder)
    table(folder / "metrics.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=TITLES, default=list(TITLES))
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs должно быть положительным")
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    meta, train, test = load("meta"), load("train"), load("test")
    sample_images(train, meta)
    for task in args.tasks:
        run(task, meta, train, test, args.epochs)
    combined_results()


if __name__ == "__main__":
    main()

