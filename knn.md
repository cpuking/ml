# SECTION V — k-Nearest Neighbours (k-NN)

```bash
pip install pandas numpy scikit-learn
```

k-NN = lazy learner: no training; to classify a point, compute the **Euclidean distance**
d = √((x₁−a₁)² + (x₂−a₂)² + …) to every training point, take the **k nearest** and use a **majority vote**.

Q1 and Q2 are done by hand-style code (prints the full distance table — copy it to your answer sheet).
Q3 and Q4 use scikit-learn (Q4 needs `StudentResult.csv`).

---

## 1) Predict Sugar from BMI and Age, k = 3

Data from the PDF (the "O" in the table is a typo for **0**).
**The PDF doesn't give the new patient** — the code uses the usual textbook query **BMI = 43.6, Age = 40**.
Change `query` if your question paper gives a different one.

```python
import numpy as np, pandas as pd
from collections import Counter

data = pd.DataFrame({
    "BMI":   [33.6, 26.6, 23.4, 43.1, 35.3, 35.9, 36.7, 25.7, 23.3, 31],
    "Age":   [50,   30,   40,   67,   23,   67,   45,   46,   29,   56],
    "Sugar": [1,    0,    0,    0,    1,    1,    1,    0,    0,    1],
})

query = (43.6, 40)        # (BMI, Age) of the new patient  <- edit if different
k = 3

data["Distance"] = np.sqrt((data.BMI - query[0]) ** 2 + (data.Age - query[1]) ** 2)
data = data.sort_values("Distance").reset_index(drop=True)
data["Rank"] = data.index + 1
print(data.round(3).to_string(index=False))

nearest = data.head(k)
print(f"\n{k} nearest neighbours:\n", nearest[["BMI", "Age", "Sugar", "Distance"]].round(3).to_string(index=False))
vote = Counter(nearest.Sugar)
print("Votes:", dict(vote))
print("Predicted Sugar =", vote.most_common(1)[0][0])
```

Expected: nearest three = (36.7,45)→1 (d≈8.52), (33.6,50)→1 (d≈14.14), (25.7,46)→0 (d≈18.88) ⇒ votes 1:2, 0:1 ⇒ **Sugar = 1**.

---

## 2) Brightness / Saturation → Red or Blue, query (20, 35)

```python
import numpy as np, pandas as pd
from collections import Counter

data = pd.DataFrame({
    "Brightness": [40, 50, 60, 10, 70, 60, 25],
    "Saturation": [20, 50, 90, 25, 70, 10, 80],
    "Class": ["Red", "Blue", "Blue", "Red", "Blue", "Red", "Blue"],
})
query = (20, 35)

data["Distance"] = np.sqrt((data.Brightness - query[0]) ** 2 + (data.Saturation - query[1]) ** 2)
data = data.sort_values("Distance").reset_index(drop=True)
print(data.round(3).to_string(index=False))

for k in (3, 5):          # PDF doesn't give k -> show k=3 (main answer) and k=5 (check)
    votes = Counter(data.head(k).Class)
    print(f"k={k}: votes={dict(votes)} -> {votes.most_common(1)[0][0]}")
```

Expected: distances 14.14 (Red), 25 (Red), 33.54 (Blue), 45.28 (Blue), 47.17 (Red) …
k=3 → Red 2 : Blue 1 ⇒ **Red**; k=5 → Red 3 : Blue 2 ⇒ **Red**.

---

## 3) k-NN on the Iris dataset

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target)

sc = StandardScaler().fit(X_train)                       # k-NN is distance based -> scale features
X_train_s, X_test_s = sc.transform(X_train), sc.transform(X_test)

# try different k
print("k  : accuracy")
best_k, best_acc = 1, 0
for k in range(1, 16, 2):
    acc = accuracy_score(y_test, KNeighborsClassifier(n_neighbors=k).fit(X_train_s, y_train).predict(X_test_s))
    print(f"{k:2d} : {acc:.4f}")
    if acc > best_acc:
        best_k, best_acc = k, acc
print("Best k =", best_k)

knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_train_s, y_train)
pred = knn.predict(X_test_s)
print("\nAccuracy:", round(accuracy_score(y_test, pred), 4))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=iris.target_names))

# predict a new flower: sepal length, sepal width, petal length, petal width
new = [[5.1, 3.5, 1.4, 0.2]]
print("New flower ->", iris.target_names[knn.predict(sc.transform(new))[0]])
```

---

## 4) Student Pass / Fail — `StudentResult.csv` (Study_Hours, Sleep_Hours → Result)

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("StudentResult.csv")
print(df.head(), "\n", df.shape, "\n")

TARGET = df.columns[-1]                                  # Result / Pass_Fail  <- edit if needed
features = ["Study_Hours", "Sleep_Hours"]
X, y = df[features], df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

knn = KNeighborsClassifier(n_neighbors=3)                # k = 3  <- change if the paper says otherwise
knn.fit(X_train, y_train)

pred = knn.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred))

# ---- the given test points ----
new = pd.DataFrame({"Study_Hours": [5, 8, 2, 7], "Sleep_Hours": [6, 8, 5, 7]})
new["Predicted_Result"] = knn.predict(new[features])
print("\nPredictions for the given students:\n", new)
```

---

## Viva one-liners

- **k too small** → noisy, overfits; **k too large** → smooth, underfits. Use an **odd k** for 2-class problems (no ties).
- **Scale features** (min-max / standardise) — otherwise the feature with the bigger range dominates the distance.
- **Lazy / instance-based learner**: prediction is slow on big data (distance to every point), "training" is just storing data.
- **Distance metrics:** Euclidean (default), Manhattan, Minkowski; **weighted k-NN** gives closer neighbours more vote.
- **Regression variant:** average the k neighbours' target values instead of voting.
