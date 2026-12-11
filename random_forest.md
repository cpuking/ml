# SECTION IV — Random Forest

```bash
pip install pandas numpy scikit-learn matplotlib
```

| Q | Data |
|---|---|
| 1 | MNIST (loaded by code; falls back to sklearn's 8x8 digits if there is no internet) |
| 2 | `RF_MentalHealthdata.csv` (Drive folder) |
| 3 | `CustomerPurchase.csv` (Drive folder) |

Random Forest = many decision trees, each trained on a **bootstrap sample** of rows and a **random subset of features**
at each split; final prediction = **majority vote** (classification). Reduces variance/overfitting of a single tree.

---

## 1) Random Forest on MNIST

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ---- load MNIST (70,000 images, 28x28 = 784 pixels) ----
try:
    from tensorflow.keras.datasets import mnist            # needs tensorflow + internet once
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X_train = X_train.reshape(len(X_train), -1) / 255.0
    X_test = X_test.reshape(len(X_test), -1) / 255.0
    print("MNIST from keras")
except Exception:
    try:
        from sklearn.datasets import fetch_openml
        from sklearn.model_selection import train_test_split
        X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
        X = X / 255.0
        X_train, X_test, y_train, y_test = train_test_split(X, y.astype(int), test_size=1/7, random_state=42)
        print("MNIST from openml")
    except Exception:
        from sklearn.datasets import load_digits                # offline fallback (8x8 digits)
        from sklearn.model_selection import train_test_split
        d = load_digits()
        X_train, X_test, y_train, y_test = train_test_split(d.data / 16.0, d.target, test_size=0.2, random_state=42)
        print("OFFLINE fallback: sklearn digits (8x8)")

print("Train:", X_train.shape, "Test:", X_test.shape)

rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
rf.fit(X_train, y_train)
pred = rf.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred))

# predict a single image
i = 0
print("Image", i, "-> predicted:", rf.predict(X_test[i:i+1])[0], "| actual:", y_test[i])
```

(Expected accuracy ≈ 96–97 % on full MNIST; training takes ~20–60 s.)

---

## 2) Random Forest on Mental Health data — `RF_MentalHealthdata.csv`

Column names are not known beforehand: the script prints them, treats the **last column as the target**
(change `TARGET` if different), one-hot encodes text features, and fills missing values.

```python
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("RF_MentalHealthdata.csv")
print(df.columns.tolist(), df.shape)
print(df.head(), "\n")
print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0], "\n")

TARGET = df.columns[-1]                                   # <- change if needed
df = df.dropna(subset=[TARGET])

X = df.drop(columns=[TARGET])
for c in X.columns:                                       # fill missing values
    if pd.api.types.is_numeric_dtype(X[c]):
        X[c] = X[c].fillna(X[c].median())
    else:
        X[c] = X[c].fillna(X[c].mode()[0])
X = pd.get_dummies(X, drop_first=True)                    # categorical -> numeric

le = LabelEncoder()
y = le.fit_transform(df[TARGET].astype(str))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
pred = rf.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=le.classes_.astype(str)))

imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Top 10 important features:\n", imp.head(10))
```

---

## 3) Random Forest on Customer purchase data — `CustomerPurchase.csv`

Columns used by the test data: `Age, Gender, Annual_Income, Spending_Score, Membership_Type` → target = last column
(e.g. `Purchase` / `Purchased`).

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load the CSV with Pandas
df = pd.read_csv("CustomerPurchase.csv")
print(df.head(), "\n", df.shape, "\n")

TARGET = df.columns[-1]                                   # <- change if the target is elsewhere
feature_cols = [c for c in df.columns if c != TARGET]

# 2. Preprocess categorical attributes (keep the encoders to reuse on the new data)
encoders = {}
for c in df.columns:
    if not pd.api.types.is_numeric_dtype(df[c]):
        encoders[c] = LabelEncoder()
        df[c] = encoders[c].fit_transform(df[c].astype(str))

X, y = df[feature_cols], df[TARGET]

# 3. Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 4. Create + train the Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# 5. Predict on the test set + accuracy
y_pred = rf.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))

# 6. Confusion matrix + classification report
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 7. Predict for the new customers
test_data = pd.DataFrame([
    [26, "Female", 5000, 85, "Basic"],
    [38, "Male", 7000, 35, "Premium"],
    [32, "Female", 35000, 78, "Gold"],
    [48, "Male", 65000, 20, "Premium"],
    [23, "Male", 18000, 65, "Basic"]
], columns=["Age", "Gender", "Annual_Income", "Spending_Score", "Membership_Type"])

new = test_data.copy()
for c in new.columns:
    if c in encoders:                                     # same encoding as training
        new[c] = encoders[c].transform(new[c].astype(str))
new = new[feature_cols]                                   # same column order as training

pred_new = rf.predict(new)
if TARGET in encoders:
    pred_new = encoders[TARGET].inverse_transform(pred_new)

test_data["Predicted_Purchase"] = pred_new
print("\nPredictions for new customers:\n", test_data)
```

> If `Gender` / `Membership_Type` in your CSV use different spellings (e.g. `F`/`M`, `gold`), `transform` will raise
> *"y contains previously unseen labels"* — print `encoders["Gender"].classes_` and make the test data match.

---

## Viva one-liners

- **Bagging + feature randomness** → de-correlated trees → lower variance than one decision tree.
- **OOB score** (`oob_score=True`): accuracy estimated on rows left out of each tree's bootstrap sample — free validation.
- **Important hyperparameters:** `n_estimators`, `max_depth`, `max_features`, `min_samples_split`.
- **Feature importance:** mean decrease in impurity (Gini) across all trees.
- No scaling needed — trees split on thresholds, so they're insensitive to feature scale.
