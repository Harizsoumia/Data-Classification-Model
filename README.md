# Iris Flower Classification with K-Nearest Neighbors (KNN)

## 📌 Project Overview

This project implements a supervised machine learning pipeline to classify iris flowers into one of three species based on four physical measurements. It uses the **K-Nearest Neighbors (KNN)** algorithm, a simple yet powerful instance-based learning method, applied to the classic **Iris dataset**.

The goal isn't just to run the model — it's to demonstrate a full understanding of the **ML workflow**: data loading, feature/target separation, train-test splitting, model fitting, prediction, and evaluation.

---

## 🧠 Concepts Demonstrated

### 1. Dataset Structure

The Iris dataset (`sklearn.datasets.load_iris`) contains:

- **150 samples**, 3 classes (`setosa`, `versicolor`, `virginica`) — 50 samples each
- **4 features per sample**: sepal length, sepal width, petal length, petal width

```python
print(iris.feature_names)  # the 4 measured attributes (the "X" variables)
print(iris.target_names)   # the 3 species labels (the "y" categories)
```

### 2. Features (X) vs. Target (y)

- `X = iris.data` → the **independent variables**: numeric measurements the model learns from.
- `y = iris.target` → the **dependent variable**: the label the model tries to predict (encoded as 0, 1, 2).

```python
print(X.shape)  # (150, 4) -> 150 samples, 4 features each
print(y.shape)  # (150,)   -> 150 corresponding labels
```

### 3. Train/Test Split

Splitting the data prevents **evaluating the model on data it already memorized**, which would give a falsely optimistic accuracy.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,     # 20% of data reserved for testing, 80% for training
    random_state=42    # fixes the random shuffle so results are reproducible
)
```

### 4. The KNN Algorithm

KNN is a **non-parametric, lazy learning algorithm**: it doesn't build an internal mathematical model of the data. Instead, it stores the training data and classifies new points based on the majority class among their **k closest neighbors** (measured by distance, typically Euclidean).

```python
model = KNeighborsClassifier(n_neighbors=3)  # k=3 -> looks at the 3 nearest points
```

- **Fitting (`model.fit`)**: for KNN, this step simply stores the training data — no real "learning"/optimization happens like in gradient-based models.
- **Predicting (`model.predict`)**: for each test point, the model computes distances to all training points, finds the 3 nearest, and assigns the majority class among them.

```python
model.fit(X_train, y_train)         # store training data
predictions = model.predict(X_test) # classify unseen samples
```

### 5. Evaluation

Accuracy measures the proportion of correct predictions out of all predictions made.

```python
accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", accuracy)
```

> Note: Accuracy alone can be misleading on imbalanced datasets, but since Iris has perfectly balanced classes (50/50/50), it's a valid metric here.

---

## 📂 Project Structure

```text
iris_knn_classifier/
│
└── knn_iris.py    # Full pipeline: load data -> split -> train -> predict -> evaluate
```

---

## ▶️ How to Run

```bash
pip install scikit-learn
python knn_iris.py
```

---

## 🔍 Why KNN Here?

- The Iris dataset is **low-dimensional (4 features)** and **linearly/near-linearly separable**, making distance-based classification highly effective.
- KNN requires **no training phase** in the traditional sense, making it ideal for quickly validating a baseline before trying more complex models.
- Choice of `k=3` balances **bias vs. variance**: too small a `k` (e.g., 1) overfits to noise, too large a `k` oversmooths decision boundaries and can misclassify near class borders.

---

## 📈 Possible Improvements

- Test different values of `k` (e.g., via cross-validation) to find the optimal neighbor count.
- Apply **feature scaling** (StandardScaler) — KNN is distance-based, so unscaled features can bias results if they're on different magnitudes (not strictly necessary here since Iris features are on similar scales, but good practice generally).
- Visualize decision boundaries in 2D using PCA for interpretability.
- Add a confusion matrix to see which species get misclassified, if any.
