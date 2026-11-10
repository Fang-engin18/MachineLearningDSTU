
# coding: utf-8

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron, LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier


# ============================================================
# 1. Загрузка датасета. Вариант 11
# ============================================================

VARIANT = 11

FILE_PATH = (
    r"C:\Users\fang\Desktop\study\MachineLearning"
    r"\lab2\data\Lab2_Dataset_Clustering.xlsx"
)


def load_variant(file_path, variant):
    """
    Загружает a, b и y из нужного блока Excel.
    В первой строке Excel находятся названия столбцов.
    """

    df = pd.read_excel(file_path, header=None)

    if not 1 <= variant <= 24:
        raise ValueError("Номер варианта должен быть от 1 до 24.")

    start = (variant - 1) * 3

    data = df.iloc[1:, start:start + 3].copy()
    data.columns = ["a", "b", "y"]

    for column in ["a", "b", "y"]:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    data = data.dropna()

    X = data[["a", "b"]].to_numpy(dtype=float)
    y_raw = data["y"].to_numpy(dtype=float)

    if not np.allclose(y_raw, np.round(y_raw)):
        raise ValueError(
            "Столбец y должен содержать целочисленные метки классов."
        )

    y = y_raw.astype(int)

    if len(X) == 0:
        raise ValueError("В выбранном варианте нет данных.")

    if len(np.unique(y)) < 2:
        raise ValueError(
            "Для классификации требуется не менее двух классов."
        )

    print("=" * 60)
    print(f"ДАТАСЕТ: ВАРИАНТ {variant}")
    print("=" * 60)
    print("Источник:", file_path)
    print("Признаки: a, b")
    print("Целевая переменная: y")
    print("Размер X:", X.shape)
    print("Размер y:", y.shape)
    print("Классы:", np.unique(y))
    print("Количество объектов по классам:")

    classes, counts = np.unique(y, return_counts=True)

    for cls, count in zip(classes, counts):
        print(f"  Класс {cls}: {count}")

    return X, y


X, y = load_variant(FILE_PATH, VARIANT)

# Имена признаков используются на всех графиках.
FEATURE_NAMES = ["a", "b"]
CLASS_LABELS = [str(c) for c in np.unique(y)]


# ============================================================
# 2. Разделение данных на обучающую и тестовую выборки
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=1,
    stratify=y
)

print("\nРаспределение классов:")
print("Весь набор:", np.unique(y, return_counts=True))
print("Обучающий:", np.unique(y_train, return_counts=True))
print("Тестовый:", np.unique(y_test, return_counts=True))

# Стандартизация признаков.
# Scaler обучается только на обучающей выборке.
sc = StandardScaler()
X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)

# Объединённые массивы нужны для отображения границ
# классификации и выделения тестовых объектов.
X_combined_std = np.vstack((X_train_std, X_test_std))
X_combined = np.vstack((X_train, X_test))
y_combined = np.hstack((y_train, y_test))

TEST_IDX = range(len(X_train), len(X_combined))
TEST_IDX_STD = range(len(X_train_std), len(X_combined_std))


# ============================================================
# 3. Функция визуализации областей классификации
# ============================================================

def plot_decision_regions(
    X,
    y,
    classifier,
    test_idx=None,
    resolution=0.04
):
    """
    Строит области, которым классификатор назначает разные классы.
    Тестовые объекты дополнительно обводятся чёрным контуром.
    """

    classes = np.unique(y)

    colors = [
        "red", "blue", "lightgreen", "gray", "cyan",
        "orange", "purple", "pink", "brown", "olive"
    ]

    markers = [
        "s", "x", "o", "^", "v",
        "D", "P", "*", "X", "<"
    ]

    color_map = ListedColormap(colors[:len(classes)])

    x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    xx1, xx2 = np.meshgrid(
        np.arange(x1_min, x1_max, resolution),
        np.arange(x2_min, x2_max, resolution)
    )

    grid = np.column_stack((xx1.ravel(), xx2.ravel()))
    Z = classifier.predict(grid).reshape(xx1.shape)

    plt.contourf(
        xx1,
        xx2,
        Z,
        alpha=0.3,
        cmap=color_map
    )

    plt.xlim(xx1.min(), xx1.max())
    plt.ylim(xx2.min(), xx2.max())

    for idx, cls in enumerate(classes):
        plt.scatter(
            X[y == cls, 0],
            X[y == cls, 1],
            alpha=0.8,
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            label=f"Класс {cls}",
            edgecolor="black",
            linewidth=0.5
        )

    if test_idx is not None:
        test_idx = list(test_idx)

        if test_idx:
            X_test_plot = X[test_idx]

            plt.scatter(
                X_test_plot[:, 0],
                X_test_plot[:, 1],
                facecolors="none",
                edgecolors="black",
                linewidths=1.2,
                marker="o",
                s=100,
                label="Тестовая выборка"
            )


def show_regions(
    X_plot,
    y_plot,
    model,
    title,
    standardized=False,
    test_idx=None
):
    plt.figure(figsize=(9, 6))

    plot_decision_regions(
        X_plot,
        y_plot,
        classifier=model,
        test_idx=test_idx
    )

    suffix = " (стандартизованные)" if standardized else ""

    plt.xlabel(FEATURE_NAMES[0] + suffix)
    plt.ylabel(FEATURE_NAMES[1] + suffix)
    plt.title(title)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.show()


def report_model(name, model, X_eval, y_eval):
    prediction = model.predict(X_eval)

    mistakes = int(np.sum(y_eval != prediction))
    accuracy = accuracy_score(y_eval, prediction)

    print(f"\n{name}")
    print("-" * 40)
    print(f"Ошибочно классифицировано: {mistakes}")
    print(f"Accuracy: {accuracy:.3f}")

    return accuracy


# ============================================================
# 4. Персептрон
# ============================================================

ppn = Perceptron(
    eta0=0.1,
    max_iter=1000,
    tol=1e-3,
    random_state=1
)

ppn.fit(X_train_std, y_train)

report_model(
    "Персептрон",
    ppn,
    X_test_std,
    y_test
)

show_regions(
    X_combined_std,
    y_combined,
    ppn,
    "Персептрон: области классификации",
    standardized=True,
    test_idx=TEST_IDX_STD
)


# ============================================================
# 5. Сигмоидальная функция
# ============================================================

def sigmoid(z):
    z = np.clip(z, -250, 250)
    return 1.0 / (1.0 + np.exp(-z))


z = np.arange(-7, 7, 0.1)
phi_z = sigmoid(z)

plt.figure(figsize=(8, 5))
plt.plot(z, phi_z)
plt.axvline(0.0, color="black")
plt.ylim(-0.1, 1.1)
plt.xlabel("z")
plt.ylabel("sigmoid(z)")
plt.title("Сигмоидальная функция")
plt.yticks([0.0, 0.5, 1.0])
plt.grid(axis="y")
plt.tight_layout()
plt.show()


# ============================================================
# 6. Функция потерь логистической регрессии
# ============================================================

def cost_1(z):
    return -np.log(np.clip(sigmoid(z), 1e-12, 1.0))


def cost_0(z):
    return -np.log(np.clip(1.0 - sigmoid(z), 1e-12, 1.0))


z = np.arange(-10, 10, 0.1)
phi_z = sigmoid(z)

c1 = cost_1(z)
c0 = cost_0(z)

plt.figure(figsize=(8, 5))
plt.plot(phi_z, c1, label="J(w), если y = 1")
plt.plot(phi_z, c0, linestyle="--", label="J(w), если y = 0")
plt.ylim(0.0, 5.1)
plt.xlim(0, 1)
plt.xlabel("sigmoid(z)")
plt.ylabel("J(w)")
plt.title("Функция потерь логистической регрессии")
plt.legend(loc="best")
plt.tight_layout()
plt.show()


# ============================================================
# 7. Самописная бинарная логистическая регрессия
# ============================================================

class LogisticRegressionGD:
    """Бинарная логистическая регрессия с градиентным спуском."""

    def __init__(self, eta=0.01, n_iter=1000, random_state=1):
        self.eta = eta
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X, y):
        if len(np.unique(y)) != 2:
            raise ValueError(
                "LogisticRegressionGD поддерживает ровно два класса."
            )

        self.classes_ = np.unique(y)

        # Кодируем два класса как 0 и 1.
        y_binary = (y == self.classes_[1]).astype(float)

        rgen = np.random.RandomState(self.random_state)

        self.w_ = rgen.normal(
            loc=0.0,
            scale=0.01,
            size=1 + X.shape[1]
        )

        self.cost_ = []

        for _ in range(self.n_iter):
            output = self.activation(self.net_input(X))
            errors = y_binary - output

            # Средний градиент делает обучение устойчивее
            # к размеру обучающей выборки.
            self.w_[1:] += (
                self.eta * X.T.dot(errors) / len(X)
            )
            self.w_[0] += self.eta * errors.mean()

            output = np.clip(output, 1e-12, 1 - 1e-12)

            cost = -np.mean(
                y_binary * np.log(output)
                + (1 - y_binary) * np.log(1 - output)
            )

            self.cost_.append(cost)

        return self

    def net_input(self, X):
        return np.dot(X, self.w_[1:]) + self.w_[0]

    def activation(self, z):
        return 1.0 / (
            1.0 + np.exp(-np.clip(z, -250, 250))
        )

    def predict(self, X):
        output = self.activation(self.net_input(X))
        return self.classes_[(output >= 0.5).astype(int)]


# Для самописной модели используем только классы 0 и 1.
binary_mask = np.isin(y_train, [0, 1])

X_train_01 = X_train_std[binary_mask]
y_train_01 = y_train[binary_mask]

if len(np.unique(y_train_01)) == 2:
    lrgd = LogisticRegressionGD(
        eta=0.01,
        n_iter=1000,
        random_state=1
    )

    lrgd.fit(X_train_01, y_train_01)

    show_regions(
        X_train_01,
        y_train_01,
        lrgd,
        "Самописная логистическая регрессия: классы 0 и 1",
        standardized=True
    )

    plt.figure(figsize=(8, 5))
    plt.plot(lrgd.cost_)
    plt.xlabel("Эпоха")
    plt.ylabel("Средняя функция потерь")
    plt.title("Обучение логистической регрессии")
    plt.tight_layout()
    plt.show()
else:
    print(
        "\nСамописная логистическая регрессия пропущена: "
        "в обучающей выборке нет обоих классов 0 и 1."
    )


# ============================================================
# 8. Логистическая регрессия scikit-learn
# ============================================================

lr = LogisticRegression(
    C=100.0,
    random_state=1,
    solver="lbfgs",
    max_iter=3000
)

lr.fit(X_train_std, y_train)

report_model(
    "Логистическая регрессия",
    lr,
    X_test_std,
    y_test
)

show_regions(
    X_combined_std,
    y_combined,
    lr,
    "Логистическая регрессия: области классификации",
    standardized=True,
    test_idx=TEST_IDX_STD
)

# Вероятности принадлежности к классам
probabilities = lr.predict_proba(X_test_std[:3])

print("\nВероятности классов для первых трёх тестовых объектов:")
print(probabilities)

print("Суммы вероятностей:")
print(probabilities.sum(axis=1))

print("Предсказанные классы:")
print(lr.predict(X_test_std[:3]))

print("Предсказание первого объекта:")
print(lr.predict(X_test_std[0].reshape(1, -1)))


# ============================================================
# 9. Влияние регуляризации на коэффициенты
# ============================================================

weights = []
params = []

for c in 10.0 ** np.arange(-5, 5):
    model = LogisticRegression(
        C=c,
        random_state=1,
        solver="lbfgs",
        max_iter=3000
    )

    model.fit(X_train_std, y_train)

    weights.append(model.coef_.copy())
    params.append(c)

weights = np.asarray(weights)
params = np.asarray(params)

plt.figure(figsize=(9, 5))

# Для каждого класса показываем коэффициенты двух признаков.
for class_idx, cls in enumerate(lr.classes_):
    coef_idx = min(class_idx, weights.shape[1] - 1)

    plt.plot(
        params,
        weights[:, coef_idx, 0],
        marker="o",
        label=f"a, класс {cls}"
    )

    plt.plot(
        params,
        weights[:, coef_idx, 1],
        linestyle="--",
        label=f"b, класс {cls}"
    )

plt.ylabel("Коэффициент модели")
plt.xlabel("C")
plt.xscale("log")
plt.title("Регуляризация логистической регрессии")
plt.legend(loc="best", fontsize=8)
plt.tight_layout()
plt.show()


# ============================================================
# 10. Линейный SVM
# ============================================================

svm_linear = SVC(
    kernel="linear",
    C=1.0,
    random_state=1
)

svm_linear.fit(X_train_std, y_train)

report_model(
    "Линейный SVM",
    svm_linear,
    X_test_std,
    y_test
)

show_regions(
    X_combined_std,
    y_combined,
    svm_linear,
    "Линейный SVM: области классификации",
    standardized=True,
    test_idx=TEST_IDX_STD
)


# ============================================================
# 11. SGDClassifier: персептрон, логистическая регрессия, hinge
# ============================================================

sgd_models = {
    "SGD: perceptron": SGDClassifier(
        loss="perceptron",
        random_state=1,
        max_iter=2000,
        tol=1e-3
    ),
    "SGD: log_loss": SGDClassifier(
        loss="log_loss",
        random_state=1,
        max_iter=2000,
        tol=1e-3
    ),
    "SGD: hinge": SGDClassifier(
        loss="hinge",
        random_state=1,
        max_iter=2000,
        tol=1e-3
    )
}

for name, model in sgd_models.items():
    model.fit(X_train_std, y_train)

    report_model(
        name,
        model,
        X_test_std,
        y_test
    )


# ============================================================
# 12. Нелинейная задача XOR
# ============================================================

np.random.seed(1)

X_xor = np.random.randn(200, 2)

y_xor = np.logical_xor(
    X_xor[:, 0] > 0,
    X_xor[:, 1] > 0
)

y_xor = np.where(y_xor, 1, -1)

plt.figure(figsize=(7, 6))

plt.scatter(
    X_xor[y_xor == 1, 0],
    X_xor[y_xor == 1, 1],
    c="blue",
    marker="x",
    label="Класс 1"
)

plt.scatter(
    X_xor[y_xor == -1, 0],
    X_xor[y_xor == -1, 1],
    c="red",
    marker="s",
    label="Класс -1"
)

plt.xlim([-3, 3])
plt.ylim([-3, 3])
plt.xlabel("Признак 1")
plt.ylabel("Признак 2")
plt.title("Нелинейно разделимая задача XOR")
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 13. SVM с RBF-ядром для XOR
# ============================================================

svm_xor = SVC(
    kernel="rbf",
    random_state=1,
    gamma=0.10,
    C=10.0
)

svm_xor.fit(X_xor, y_xor)

show_regions(
    X_xor,
    y_xor,
    svm_xor,
    "SVM с RBF-ядром для XOR"
)


# ============================================================
# 14. RBF-SVM на варианте 11
# ============================================================

for gamma, c in [(0.2, 1.0), (100.0, 1.0)]:
    svm_rbf = SVC(
        kernel="rbf",
        random_state=1,
        gamma=gamma,
        C=c
    )

    svm_rbf.fit(X_train_std, y_train)

    report_model(
        f"RBF-SVM (gamma={gamma}, C={c})",
        svm_rbf,
        X_test_std,
        y_test
    )

    show_regions(
        X_combined_std,
        y_combined,
        svm_rbf,
        f"RBF-SVM: gamma={gamma}, C={c}",
        standardized=True,
        test_idx=TEST_IDX_STD
    )


# ============================================================
# 15. Критерии неопределённости: Gini, энтропия, ошибка
# ============================================================

def gini(p):
    return 2 * p * (1 - p)


def entropy(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def error(p):
    return 1 - np.maximum(p, 1 - p)


x = np.arange(0.0, 1.0, 0.01)

ent = entropy(x)
scaled_ent = ent * 0.5
gini_values = gini(x)
err = error(x)

plt.figure(figsize=(9, 6))

plt.plot(x, ent, label="Энтропия")
plt.plot(x, scaled_ent, linestyle="--", label="Энтропия (× 0.5)")
plt.plot(x, gini_values, label="Индекс Джини")
plt.plot(x, err, linestyle="-.", label="Ошибка классификации")

plt.axhline(y=0.5, linewidth=1, color="black", linestyle=":")
plt.axhline(y=1.0, linewidth=1, color="black", linestyle=":")

plt.ylim([0, 1.1])
plt.xlabel("p(i=1)")
plt.ylabel("Индекс неопределённости")
plt.title("Критерии оценки неоднородности классов")
plt.legend(loc="best")
plt.tight_layout()
plt.show()


# ============================================================
# 16. Дерево решений
# ============================================================

tree_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    random_state=1
)

tree_model.fit(X_train, y_train)

report_model(
    "Дерево решений",
    tree_model,
    X_test,
    y_test
)

show_regions(
    X_combined,
    y_combined,
    tree_model,
    "Дерево решений: области классификации",
    standardized=False,
    test_idx=TEST_IDX
)

plt.figure(figsize=(12, 8))

plot_tree(
    tree_model,
    filled=True,
    rounded=True,
    class_names=[str(c) for c in tree_model.classes_],
    feature_names=FEATURE_NAMES,
    fontsize=9
)

plt.title("Дерево решений — вариант 11")
plt.tight_layout()
plt.savefig("tree.png", dpi=300)
plt.show()


# ============================================================
# 17. Случайный лес
# ============================================================

forest = RandomForestClassifier(
    criterion="gini",
    n_estimators=25,
    random_state=1,
    n_jobs=2
)

forest.fit(X_train, y_train)

report_model(
    "Случайный лес",
    forest,
    X_test,
    y_test
)

show_regions(
    X_combined,
    y_combined,
    forest,
    "Случайный лес: области классификации",
    standardized=False,
    test_idx=TEST_IDX
)


# ============================================================
# 18. Метод k ближайших соседей
# ============================================================

knn = KNeighborsClassifier(
    n_neighbors=5,
    p=2,
    metric="minkowski"
)

knn.fit(X_train_std, y_train)

report_model(
    "K ближайших соседей (KNN)",
    knn,
    X_test_std,
    y_test
)

show_regions(
    X_combined_std,
    y_combined,
    knn,
    "KNN: области классификации",
    standardized=True,
    test_idx=TEST_IDX_STD
)


# ============================================================
# 19. Сводное сравнение моделей
# ============================================================

models = {
    "Персептрон": ppn,
    "Логистическая регрессия": lr,
    "Линейный SVM": svm_linear,
    "Дерево решений": tree_model,
    "Случайный лес": forest,
    "KNN": knn,
    "SGD perceptron": sgd_models["SGD: perceptron"],
    "SGD log_loss": sgd_models["SGD: log_loss"],
    "SGD hinge": sgd_models["SGD: hinge"]
}

results = []

for name, model in models.items():
    if name in ("Дерево решений", "Случайный лес"):
        X_eval = X_test
    else:
        X_eval = X_test_std

    predictions = model.predict(X_eval)

    results.append({
        "Модель": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Ошибок": int(np.sum(predictions != y_test))
    })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n" + "=" * 60)
print("ИТОГОВОЕ СРАВНЕНИЕ МОДЕЛЕЙ — ВАРИАНТ 11")
print("=" * 60)
print(results_df.to_string(index=False))

plt.figure(figsize=(10, 6))

plt.barh(
    results_df["Модель"],
    results_df["Accuracy"]
)

plt.xlabel("Accuracy")
plt.ylabel("Алгоритм")
plt.title("Сравнение качества классификации")
plt.xlim(0, 1.05)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

print("\nРабота программы завершена.")
