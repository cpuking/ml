# SECTION III — Naive Bayes

```bash
pip install pandas numpy scikit-learn
```

Datasets (from the Drive folder), keep them next to the script:

| Q | File | Notes |
|---|---|---|
| 1 | `multinomial_naive_bayes_text_dataset for slip.csv` | text + label (Technology / Sports / Politics / Entertainment) |
| 2 | `naive_bayes_student_performance_dataset.csv` | features + last column = performance class |
| 3 | `Weather.csv` | Outlook, Temperature, Humidity, Wind, Play (last column = class) |

**Bayes theorem used everywhere:**  P(C | x) = P(x | C) · P(C) / P(x).  Naive = features are independent given class,
so P(x | C) = Π P(xᵢ | C). We pick the class with the **maximum posterior** (P(x) is the same for every class, so it is dropped).

Column names are not known in advance, so every script **prints the columns** and assumes
*last column = class label* (for Q1 the text column is auto-detected). Change `LABEL` / `TEXT` at the top if needed.

---

## 1) Multinomial Naive Bayes — text classification

Idea: P(word | class) = (count of word in class + 1) / (total words in class + vocabulary size)   ← Laplace smoothing.

```python
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("multinomial_naive_bayes_text_dataset for slip.csv")
print(df.columns.tolist(), df.shape)
print(df.head(), "\n")

# --- detect columns: label = column named label/category/class else last; text = the other ---
lab_names = [c for c in df.columns if c.lower() in ("label", "category", "class", "topic", "target")]
LABEL = lab_names[0] if lab_names else df.columns[-1]
TEXT = [c for c in df.columns if c != LABEL][0]
print("TEXT column :", TEXT, "| LABEL column:", LABEL)

X_train, X_test, y_train, y_test = train_test_split(
    df[TEXT].astype(str), df[LABEL], test_size=0.25, random_state=42, stratify=df[LABEL])

vec = CountVectorizer(lowercase=True, stop_words="english")
Xtr = vec.fit_transform(X_train).toarray()           # word-count matrix
Xte = vec.transform(X_test).toarray()
vocab_size = Xtr.shape[1]

# ---------- FROM SCRATCH ----------
classes = np.unique(y_train)
log_prior, log_like = {}, {}
for c in classes:
    rows = Xtr[(y_train == c).values]
    log_prior[c] = np.log(len(rows) / len(Xtr))                       # P(C)
    word_counts = rows.sum(axis=0) + 1                                # Laplace smoothing
    log_like[c] = np.log(word_counts / word_counts.sum())             # log P(word | C)

def predict_scratch(x_counts):
    scores = {c: log_prior[c] + (x_counts * log_like[c]).sum() for c in classes}
    return max(scores, key=scores.get)

pred_scratch = [predict_scratch(x) for x in Xte]
print("\nFrom-scratch accuracy:", round(accuracy_score(y_test, pred_scratch), 4))

# ---------- SKLEARN (cross-check) ----------
clf = MultinomialNB(alpha=1.0).fit(Xtr, y_train)
pred = clf.predict(Xte)
print("sklearn MultinomialNB accuracy:", round(accuracy_score(y_test, pred), 4))
print("\nConfusion matrix:\n", confusion_matrix(y_test, pred, labels=clf.classes_))
print("\n", classification_report(y_test, pred))

# ---------- Predict new sentences ----------
new_docs = ["The new smartphone has a faster processor and better camera",
            "The team won the football match in the final minute",
            "The parliament passed the new election bill",
            "The movie star won an award at the film festival"]
for d, p in zip(new_docs, clf.predict(vec.transform(new_docs).toarray())):
    print(f"{p:15s} <- {d}")
```

---

## 2) Naive Bayes optimal classifier — `naive_bayes_student_performance_dataset.csv`

Implemented from scratch: prior × likelihood for every class → **posterior** → class with the highest posterior
(that is the Bayes-optimal decision rule under the naive independence assumption).
Categorical columns use frequency counts (+ Laplace smoothing); numeric columns with many distinct values
use a Gaussian likelihood.

```python
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("naive_bayes_student_performance_dataset.csv").dropna()
print(df.columns.tolist(), df.shape)
print(df.head(), "\n")

LABEL = df.columns[-1]                                  # change if the class column is elsewhere
features = [c for c in df.columns if c != LABEL]
is_num = {c: (pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 10) for c in features}

train, test = train_test_split(df, test_size=0.25, random_state=42, stratify=df[LABEL])

class NaiveBayesOptimal:
    def fit(self, data):
        self.classes = sorted(data[LABEL].unique())
        self.prior = {c: (data[LABEL] == c).mean() for c in self.classes}        # P(C)
        self.stats = {}
        for c in self.classes:
            sub = data[data[LABEL] == c]
            for f in features:
                if is_num[f]:
                    self.stats[(c, f)] = (sub[f].mean(), sub[f].std() + 1e-9)    # mean, std
                else:
                    k = data[f].nunique()
                    counts = sub[f].value_counts()
                    self.stats[(c, f)] = {v: (counts.get(v, 0) + 1) / (len(sub) + k)  # Laplace
                                          for v in data[f].unique()}
        return self

    def posteriors(self, row):
        scores = {}
        for c in self.classes:
            logp = np.log(self.prior[c])
            for f in features:
                if is_num[f]:
                    m, s = self.stats[(c, f)]
                    logp += -0.5 * np.log(2 * np.pi * s**2) - (row[f] - m) ** 2 / (2 * s**2)
                else:
                    logp += np.log(self.stats[(c, f)].get(row[f], 1e-6))
            scores[c] = logp
        mx = max(scores.values())
        exp = {c: np.exp(v - mx) for c, v in scores.items()}
        tot = sum(exp.values())
        return {c: v / tot for c, v in exp.items()}                       # normalised posteriors

    def predict_row(self, row):
        post = self.posteriors(row)
        return max(post, key=post.get)

model = NaiveBayesOptimal().fit(train)
pred = [model.predict_row(r) for _, r in test.iterrows()]

print("Accuracy:", round(accuracy_score(test[LABEL], pred), 4))
print("Confusion matrix:\n", confusion_matrix(test[LABEL], pred, labels=model.classes))
print(classification_report(test[LABEL], pred))

print("Priors:", {k: round(v, 3) for k, v in model.prior.items()})
sample = test.iloc[0]
print("\nSample:", sample[features].to_dict())
print("Posteriors:", {k: round(v, 4) for k, v in model.posteriors(sample).items()})
print("Predicted :", model.predict_row(sample), "| Actual:", sample[LABEL])
```

---

## 3) Naive Bayes on `Weather.csv` (Pandas + encoding + posteriors + argmax)

```python
import numpy as np, pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("Weather.csv")
df.columns = [c.strip() for c in df.columns]
print(df, "\n")

LABEL = df.columns[-1]                                   # e.g. Play
features = [c for c in df.columns if c != LABEL]

# ---- encode categorical attributes ----
enc = {}
data = df.copy()
for c in df.columns:
    if not pd.api.types.is_numeric_dtype(df[c]):          # text/categorical column
        df[c] = df[c].astype(str).str.strip()
        enc[c] = LabelEncoder().fit(df[c])
        data[c] = enc[c].transform(df[c])
print("Encoded data:\n", data, "\n")

classes = sorted(data[LABEL].unique())

def posterior(sample):                                    # sample: dict {feature: encoded value}
    scores = {}
    for c in classes:
        sub = data[data[LABEL] == c]
        p = len(sub) / len(data)                          # prior P(C)
        for f in features:
            n_vals = data[f].nunique()
            p *= ((sub[f] == sample[f]).sum() + 1) / (len(sub) + n_vals)   # P(f | C), Laplace
        scores[c] = p                                     # un-normalised posterior
    total = sum(scores.values())
    return {c: v / total for c, v in scores.items()}

# ---- new sample to classify: edit the VALUES (use the original text labels) ----
# default = first row of the file; replace with e.g. {"Outlook": "Sunny", "Temperature": "Cool", ...}
new_raw = df.iloc[0][features].to_dict()
print("Sample to classify:", new_raw)
sample = {f: enc[f].transform([new_raw[f]])[0] if f in enc else new_raw[f] for f in features}

post = posterior(sample)
for c in classes:
    name = enc[LABEL].inverse_transform([c])[0] if LABEL in enc else c
    print(f"P({LABEL}={name} | sample) = {post[c]:.4f}")

best = max(post, key=post.get)                            # maximum posterior
print("\nPredicted class:", enc[LABEL].inverse_transform([best])[0] if LABEL in enc else best)

# ---- cross-check with sklearn ----
from sklearn.naive_bayes import CategoricalNB
clf = CategoricalNB(alpha=1).fit(data[features], data[LABEL])
print("sklearn CategoricalNB says:", clf.predict(pd.DataFrame([sample]))[0],
      "| probs:", clf.predict_proba(pd.DataFrame([sample])).round(4))
```

---

## 4) Gaussian Naive Bayes — `adult.csv` (15 attributes, target = `income`)   [Lab book Assignment 6, Q1 a–p]

Kaggle path in the PDF: `/kaggle/input/adult-dataset/adult.csv`. On your laptop put `adult.csv` next to the script and
change `PATH`. The loader handles both versions of the file (with or without a header row).

```bash
pip install pandas numpy scikit-learn
```

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

PATH = "adult.csv"        # Kaggle: "/kaggle/input/adult-dataset/adult.csv"
names = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
         "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week",
         "native_country", "income"]

# ---- load (file may or may not have a header row) ----
first = open(PATH).readline().lower()
df = pd.read_csv(PATH, skipinitialspace=True) if first.startswith("age") \
     else pd.read_csv(PATH, header=None, names=names, skipinitialspace=True)
df.columns = [c.strip().replace("-", "_").replace(".", "_") for c in df.columns]
print(df.shape); print(df.head()); df.info()

# ---- a) categorical vs numerical variables, missing values, frequency counts ----
categorical = [c for c in df.columns if df[c].dtype == "O"]
numerical   = [c for c in df.columns if df[c].dtype != "O"]
print("\nCategorical variables:", categorical)
print("Numerical variables  :", numerical)
print("\nMissing values (NaN):\n", df.isnull().sum())
for c in categorical:
    print(f"\n--- {c} ---")
    print(df[c].value_counts())
    print(df[c].value_counts() / len(df))           # frequency distribution (proportions)

# ---- b) '?' means missing in workclass, occupation, native_country -> NaN ----
df["workclass"]      = df["workclass"].replace("?", np.nan)
df["occupation"]     = df["occupation"].replace("?", np.nan)
df["native_country"] = df["native_country"].replace("?", np.nan)

# ---- c) labels / frequency distribution of these three ----
for c in ["workclass", "occupation", "native_country"]:
    print(f"\n{c}: labels = {df[c].unique()}")
    print(df[c].value_counts(dropna=False))

# ---- d) categorical variables with missing data -> impute with most frequent value ----
print("\nCategorical columns with missing data:",
      [c for c in categorical if df[c].isnull().sum() > 0])
for c in ["workclass", "occupation", "native_country"]:
    df[c] = df[c].fillna(df[c].mode()[0])
print("Missing after imputation:\n", df[categorical].isnull().sum())

# ---- e) explore numerical variables ----
print("\nNumerical describe:\n", df[numerical].describe().T)
print("Missing in numerical:\n", df[numerical].isnull().sum())

# ---- f) feature variables and target ----
X = df.drop("income", axis=1)
y = df["income"]

# ---- g) train / test split, check no NaN remain ----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
print("\nShapes:", X_train.shape, X_test.shape)
print("NaN in train/test:", X_train.isnull().sum().sum(), X_test.isnull().sum().sum())

# ---- h) one-hot encode the categorical features ----
cat_cols = ["workclass", "education", "marital_status", "occupation",
            "relationship", "race", "sex", "native_country"]
X_train = pd.get_dummies(X_train, columns=cat_cols)
X_test  = pd.get_dummies(X_test,  columns=cat_cols)
X_test  = X_test.reindex(columns=X_train.columns, fill_value=0)     # same columns in both
print("After one-hot:", X_train.shape, X_test.shape)

# ---- i) feature scaling with RobustScaler ----
cols = X_train.columns
scaler = RobustScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=cols)   # fit on TRAIN only
X_test  = pd.DataFrame(scaler.transform(X_test),      columns=cols)

# ---- j) fit GaussianNB ----
gnb = GaussianNB()
gnb.fit(X_train, y_train)

# ---- k) predict ----
y_pred = gnb.predict(X_test)

# ---- l) accuracy ----
print("\nModel accuracy score:", round(accuracy_score(y_test, y_pred), 4))

# ---- m) over / under fitting: compare train vs test accuracy ----
train_acc = gnb.score(X_train, y_train)
test_acc  = gnb.score(X_test, y_test)
print("Training-set score:", round(train_acc, 4))
print("Test-set score    :", round(test_acc, 4))
# similar scores -> no over-fitting. Both low -> under-fitting. Train >> test -> over-fitting.

# ---- n) null accuracy = accuracy of always predicting the most frequent class ----
null_acc = y_test.value_counts().max() / len(y_test)
print("Null accuracy     :", round(null_acc, 4))
print("NB beats the null accuracy" if test_acc > null_acc else "NB does NOT beat the null accuracy")

# ---- o) confusion matrix ----
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion matrix:\n", cm)
print("True Positives  =", cm[1, 1], "| True Negatives  =", cm[0, 0])
print("False Positives =", cm[0, 1], "| False Negatives =", cm[1, 0])

# ---- p) classification report ----
print(classification_report(y_test, y_pred))
```

Notes for the answer:
- `GaussianNB` assumes each (scaled) feature is normally distributed within each class — fine as a baseline; one-hot columns aren't really Gaussian, which is why NB accuracy on this data is ~0.80 and not higher.
- The scaler is **fit on the training data only** and only `transform`ed on the test data (no leakage).
- If `income` values come as `<=50K` / `>50K` (with or without a trailing `.`) nothing needs changing — they are just two classes.

---

## Viva one-liners

- **Why "naive"?** assumes features are conditionally independent given the class.
- **Why Laplace (add-1) smoothing?** a word/value never seen with a class would give probability 0 and wipe out the whole product.
- **Why log-probabilities in text NB?** multiplying hundreds of tiny numbers underflows; sum of logs is equivalent.
- **Multinomial vs Gaussian vs Categorical NB:** word counts / continuous values / discrete categories.
- **Bayes optimal rule:** choose argmax over classes of P(C) Π P(xᵢ | C).
