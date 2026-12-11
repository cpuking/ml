# SECTION I — Neural Networks (Keras Sequential)

Questions: a, b, d, e, f, g, h  (the PDF has no item "c")

```bash
pip install tensorflow scikit-learn pandas numpy
```

Datasets (diabetes.csv, heart.csv) -> download from the Drive folder in the PDF and keep them in the
same folder as your script. Iris comes built-in with scikit-learn.

---

## Logic gates: a (AND), b (OR), d (XOR), h (NAND / NOR)

Save as `gates.py`  ->  run: `python3 gates.py`

```python
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype="float32")

def run_gate(name, y, hidden=None, epochs=300, lr=0.1):
    """hidden=None -> single neuron (a perceptron). hidden=n -> one hidden layer of n neurons."""
    y = np.array(y, dtype="float32")
    keras.utils.set_random_seed(1)
    model = keras.Sequential([keras.Input(shape=(2,))])
    if hidden:
        model.add(layers.Dense(hidden, activation="tanh"))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X, y, epochs=epochs, verbose=0)
    pred = (model.predict(X, verbose=0) > 0.5).astype(int).ravel()
    acc = (pred == y).mean()
    arch = "single neuron" if not hidden else f"hidden={hidden}"
    print(f"\n{name} [{arch}]  accuracy = {acc:.2f}")
    print("  input -> target -> predicted")
    for xi, t, p in zip(X.astype(int), y.astype(int), pred):
        print(f"  {xi} -> {t} -> {p}")
    return model

# a) AND
run_gate("AND", [0, 0, 0, 1])

# b) OR
run_gate("OR", [0, 1, 1, 1])

# d) XOR : single neuron FAILS (accuracy can never reach 100%)
run_gate("XOR", [0, 1, 1, 0])
# ...and a hidden layer FIXES it (shows why)
run_gate("XOR", [0, 1, 1, 0], hidden=4, epochs=600, lr=0.05)

# h) NAND and NOR
run_gate("NAND", [1, 1, 1, 0])
run_gate("NOR",  [1, 0, 0, 0])
```

### Comment to write for (d) XOR

A single neuron (no hidden layer) computes `sigmoid(w1*x1 + w2*x2 + b)`, so its decision boundary is a
single **straight line**. In XOR the points (0,0),(1,1) belong to class 0 and (0,1),(1,0) belong to
class 1; **no single straight line can separate them** (XOR is *not linearly separable*). So the
network gets stuck at 50–75 % accuracy however long it is trained. Adding a **hidden layer** with a
non-linear activation (tanh/relu) lets the network combine two lines (XOR = (x1 OR x2) AND NOT(x1 AND x2))
and solves it (Minsky & Papert, 1969).

### Comment to write for (h) NAND / NOR

The question says "comment on the inability", but be careful: **NAND and NOR ARE linearly separable**
(they are just AND/OR with the output inverted), so a single neuron classifies them with 100 %
accuracy (weights become negative, e.g. NAND: w1 = w2 = -2, b = +3). Only XOR / XNOR need a hidden layer.
If your examiner expects "inability", say clearly: the single-layer limitation applies to XOR/XNOR, and
NAND/NOR work because they are linearly separable — the output above proves it.

---

## Common helper for e, f, g (put this at the top of the file)

```python
import numpy as np, pandas as pd, itertools
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

def prepare(X, y, test_size=0.2):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y)
    sc = StandardScaler().fit(X_tr)
    return sc.transform(X_tr), sc.transform(X_te), np.array(y_tr), np.array(y_te)

def build_and_eval(X_tr, X_te, y_tr, y_te, n_classes, hidden=(16, 8), lr=0.01, epochs=100):
    keras.utils.set_random_seed(42)
    model = keras.Sequential([keras.Input(shape=(X_tr.shape[1],))])
    for units in hidden:
        model.add(layers.Dense(units, activation="relu"))
    model.add(layers.Dense(n_classes, activation="softmax"))
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_tr, y_tr, epochs=epochs, batch_size=32, verbose=0)
    return model.evaluate(X_te, y_te, verbose=0)[1]

def tune(X_tr, X_te, y_tr, y_te, n_classes):
    archs  = [(8,), (16, 8), (32, 16, 8)]     # architecture
    lrs    = [0.1, 0.01, 0.001]                # learning rate
    epochs = [30, 60, 100]                     # epochs (keep small: grid = 27 runs)
    rows = []
    for a, lr, ep in itertools.product(archs, lrs, epochs):
        acc = build_and_eval(X_tr, X_te, y_tr, y_te, n_classes, a, lr, ep)
        rows.append({"architecture": str(a), "lr": lr, "epochs": ep, "test_acc": round(acc, 4)})
    res = pd.DataFrame(rows).sort_values("test_acc", ascending=False)
    print(res.to_string(index=False))
    print("\nBEST:\n", res.iloc[0].to_dict())
    return res
```

---

## e) Iris dataset

```python
from sklearn.datasets import load_iris

iris = load_iris()
X_tr, X_te, y_tr, y_te = prepare(iris.data, iris.target)
tune(X_tr, X_te, y_tr, y_te, n_classes=3)
```

## f) Diabetes dataset  (`diabetes.csv` — target column is `Outcome`)

```python
df = pd.read_csv("diabetes.csv")
print(df.head(), df.shape)

target = "Outcome"                      # change if your column has another name
X = pd.get_dummies(df.drop(columns=[target]))
y = df[target]
X_tr, X_te, y_tr, y_te = prepare(X, y)
tune(X_tr, X_te, y_tr, y_te, n_classes=2)
```

## g) Heart dataset  (`heart.csv` — target column is usually `target` or `HeartDisease`)

```python
df = pd.read_csv("heart.csv")
print(df.head(), df.shape)

target = "target"                       # or "HeartDisease" / df.columns[-1]
X = pd.get_dummies(df.drop(columns=[target]))
y = pd.factorize(df[target])[0]         # makes labels 0..n-1 even if they are text
X_tr, X_te, y_tr, y_te = prepare(X, y)
tune(X_tr, X_te, y_tr, y_te, n_classes=len(np.unique(y)))
```

### What to say about the tuning (viva)

- **Learning rate**: 0.1 can overshoot/unstable, 0.001 learns slowly (needs more epochs), 0.01 is usually the sweet spot with Adam.
- **Architecture**: more layers/neurons = more capacity; on small tables (Iris ~150 rows, Pima ~768) a deeper net gives little gain and can overfit.
- **Epochs**: too few = underfitting; too many = overfitting (train acc up, test acc flat/down).
- Inputs are standardised (`StandardScaler`) because NNs train badly on unscaled features.
