# SECTION 0 — Python Basics for ML (Lab book Assignments 1, 2, 3)

Covers: math / NumPy / SciPy (Assignment 1), Pandas + Matplotlib (Assignment 2),
dataset creation + statistics + pre-processing (Assignment 3).

```bash
pip install numpy scipy pandas matplotlib scikit-learn
```

Each block below is independent — copy one block into a `.py` file (or a Colab cell) and run it.

---

# ASSIGNMENT 1 — math, NumPy, SciPy

## 1a) `math` functions — floor, ceil, sqrt, isqrt, gcd

```python
import math

print(math.floor(3.7), math.floor(-2.3))     # 3  -3   (largest integer <= x)
print(math.ceil(3.2), math.ceil(-2.7))       # 4  -2   (smallest integer >= x)
print(math.sqrt(25), math.sqrt(2))           # 5.0 1.4142135623730951
print(math.isqrt(25), math.isqrt(26))        # 5 5     (integer sqrt, Python 3.8+)
print(math.gcd(48, 18), math.gcd(17, 5))     # 6 1

# a few more from the math library
print(math.factorial(5), math.pow(2, 10), math.fabs(-4.5))
print(math.log(100, 10), math.exp(1), math.pi, math.e)
print(math.sin(math.pi / 2), math.cos(0), math.degrees(math.pi), math.radians(180))
print(math.lcm(4, 6))                        # 12 (Python 3.9+)
```

## 1b) Array attributes (ndim, shape, size) and methods (sum, mean, sort, sin)

```python
import numpy as np

a = np.array([[5, 2, 9], [1, 7, 3]])
print("ndim :", a.ndim)          # 2
print("shape:", a.shape)         # (2, 3)
print("size :", a.size)          # 6
print("dtype:", a.dtype)

print("sum  :", a.sum(), a.sum(axis=0), a.sum(axis=1))   # total / per column / per row
print("mean :", a.mean(), a.mean(axis=0))
print("min/max:", a.min(), a.max())
print("sorted rows:\n", np.sort(a, axis=1))
print("sin  :", np.sin(a))
print("sqrt :", np.sqrt(a))
```

## 1c) `det()` and `eig()` with NumPy

```python
import numpy as np

m = np.array([[1, 2], [3, 4]])
print("Determinant:", np.linalg.det(m))                  # -2.0 (floating point: -2.0000000000000004)

m2 = np.array([[2, 2], [1, 3]])
vals, vecs = np.linalg.eig(m2)
print("Eigenvalues :", vals)                             # [1. 4.]
print("Eigenvectors (columns):\n", vecs)
```

## 1d) 1-D list -> 2-D and 3-D matrix

```python
import numpy as np

my_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
arr = np.array(my_list)
print("1D:", arr, arr.shape)

m2d = arr.reshape(3, 4)          # 3*4 = 12
print("2D:\n", m2d, m2d.shape)

m3d = arr.reshape(2, 2, 3)       # 2*2*3 = 12
print("3D:\n", m3d, m3d.shape)

print(arr.reshape(2, -1).shape)  # -1 = let NumPy work out the column count
```

## 1e) `numpy.random.Generator` and matrix operations

```python
import numpy as np

rng = np.random.default_rng(seed=42)            # seed -> reproducible
print("uniform 2x3:\n", rng.random(size=(2, 3)))
print("integers 3x3 (1..10):\n", rng.integers(low=1, high=11, size=(3, 3)))
print("normal 2x2:\n", rng.normal(loc=0, scale=1, size=(2, 2)))

A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
B = np.array([[9, 8, 7], [6, 5, 4], [3, 2, 1]])
print("A @ B (np.dot):\n", A @ B)
print("A.T:\n", A.T)
print("A + B (element-wise):\n", A + B)
print("A * B (element-wise):\n", A * B)
```

## 1f) Determinant with SciPy

```python
import numpy as np
from scipy import linalg

A = np.array([[3, 1, 4], [1, 5, 9], [2, 6, 5]])
print("Matrix A:\n", A)
print("Determinant of A:", linalg.det(A))       # -90.0
```

## 1g) Eigenvalues / eigenvectors with SciPy

```python
import numpy as np
from scipy.linalg import eig

A = np.array([[2, 1], [1, 2]])
vals, vecs = eig(A)
print("Eigenvalues:", vals)                     # [3.+0.j 1.+0.j]  (complex dtype, imaginary part 0)
print("Eigenvectors (columns):\n", vecs)
print("real parts only:", vals.real)
```

---

# ASSIGNMENT 2 — Pandas and Matplotlib

## 2a–2e) Pandas Series

```python
import numpy as np
import pandas as pd

# a) create a Series and display
s = pd.Series([10, 20, 30, 40, 50])
print(s)

# b) access the index and the values
print("index :", s.index)
print("values:", s.values)

# c) compare a NumPy array with a pandas Series
arr = np.array([10, 20, 30, 40, 50])
print(type(arr), type(s))
print("arr + 5:", arr + 5)
print("s   + 5:\n", s + 5)          # same maths, but the Series keeps its index and labels

# d) Series with individual (custom) indices
marks = pd.Series([85, 90, 78], index=["Maths", "Physics", "Chemistry"])
print(marks)

# e) access a single value
print(marks["Physics"])             # by label
print(marks.iloc[0])                # by position
```

## 2f) Load a dataset into a DataFrame

```python
import pandas as pd
from sklearn.datasets import load_iris

# df = pd.read_csv("data.csv")                   # your own CSV  (edit the file name)
# a built-in dataset, as a DataFrame:
iris = load_iris(as_frame=True)
df = iris.frame
print(df.head())
print(df.shape)
df.info()
print(df.describe())
```

## 2g) Matplotlib — the usual plots

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df = iris.frame
x = np.linspace(0, 2 * np.pi, 50)

fig, ax = plt.subplots(2, 3, figsize=(14, 8))

ax[0, 0].plot(x, np.sin(x), label="sin", color="blue")           # line plot
ax[0, 0].plot(x, np.cos(x), label="cos", color="red", linestyle="--")
ax[0, 0].set_title("Line plot"); ax[0, 0].set_xlabel("x"); ax[0, 0].set_ylabel("y"); ax[0, 0].legend()

ax[0, 1].bar(["A", "B", "C", "D"], [23, 17, 35, 29], color="teal")   # bar chart
ax[0, 1].set_title("Bar chart")

ax[0, 2].scatter(df["sepal length (cm)"], df["petal length (cm)"],
                 c=df["target"], cmap="viridis")                     # scatter
ax[0, 2].set_title("Scatter (iris)"); ax[0, 2].set_xlabel("sepal length"); ax[0, 2].set_ylabel("petal length")

ax[1, 0].hist(df["sepal length (cm)"], bins=15, color="orange", edgecolor="black")   # histogram
ax[1, 0].set_title("Histogram")

ax[1, 1].pie([40, 30, 20, 10], labels=["P", "Q", "R", "S"], autopct="%1.1f%%")      # pie chart
ax[1, 1].set_title("Pie chart")

ax[1, 2].boxplot([df[c] for c in iris.feature_names])      # box plot
ax[1, 2].set_xticklabels(["SL", "SW", "PL", "PW"])
ax[1, 2].set_title("Box plot")

plt.tight_layout()
plt.savefig("plots.png")        # also saves a file
plt.show()
```

---

# ASSIGNMENT 3 — Datasets, statistics, pre-processing

## 3.i) Creating datasets with Pandas (5 ways)

```python
import numpy as np
import pandas as pd

# 1. from a dictionary
df1 = pd.DataFrame({"Name": ["Alice", "Bob", "Charlie"], "Age": [25, 30, 22], "City": ["New York", "London", "Paris"]})

# 2. from a list of lists
df2 = pd.DataFrame([["Alice", 25, "New York"], ["Bob", 30, "London"], ["Charlie", 22, "Paris"]],
                   columns=["Name", "Age", "City"])

# 3. from a list of dictionaries
df3 = pd.DataFrame([{"Name": "Alice", "Age": 25, "City": "New York"},
                    {"Name": "Bob", "Age": 30, "City": "London"},
                    {"Name": "Charlie", "Age": 22, "City": "Paris"}])

# 4. from a NumPy array
df4 = pd.DataFrame(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), columns=["ColA", "ColB", "ColC"])

# 5. from external files
#    df5 = pd.read_csv("data.csv");  df6 = pd.read_excel("data.xlsx")   (needs: pip install openpyxl)

for d in (df1, df2, df3, df4):
    print(d, "\n")
df1.to_csv("people.csv", index=False)          # save one so 3.ii can load it
```

## 3.ii–3.iv) Loading datasets

```python
import pandas as pd
from sklearn.datasets import load_iris, load_digits, load_diabetes

df = pd.read_csv("people.csv")                       # ii) CSV with pandas (Colab: '/content/drive/MyDrive/...csv')
print(df)

iris = load_iris();         X_iris, y_iris = iris.data, iris.target          # iii) sklearn built-ins
digits = load_digits();     X_dig, y_dig = digits.data, digits.target
diab = load_diabetes();     X_dia, y_dia = diab.data, diab.target
print(X_iris.shape, X_dig.shape, X_dia.shape)

# iv) Google Colab upload (works only inside Colab)
# from google.colab import files
# uploaded = files.upload()
```

## 3a) Mean, Median, Mode, Variance, Standard Deviation

```python
import statistics as st
import numpy as np
import pandas as pd
from scipy import stats

data = [12, 15, 12, 18, 20, 22, 15, 12, 30, 25]

# --- statistics module ---
print("Mean    :", st.mean(data))
print("Median  :", st.median(data))
print("Mode    :", st.mode(data))
print("Variance (sample)    :", st.variance(data))
print("Variance (population):", st.pvariance(data))
print("Std dev (sample)     :", st.stdev(data))
print("Std dev (population) :", st.pstdev(data))

# --- NumPy (note ddof: np.var/np.std default to POPULATION) ---
a = np.array(data)
print("\nNumPy mean/median:", a.mean(), np.median(a))
print("NumPy var/std (population):", a.var(), a.std())
print("NumPy var/std (sample, ddof=1):", a.var(ddof=1), a.std(ddof=1))
print("SciPy mode:", stats.mode(a, keepdims=False).mode)

# --- on a real dataset column with pandas (pandas var/std default to SAMPLE) ---
df = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv")   # or your own CSV
col = df["sepal_length"]
print("\nIris sepal_length  mean:", col.mean(), " median:", col.median(), " mode:", col.mode().tolist())
print("var:", col.var(), " std:", col.std())
print(df.describe())
```

## 3b) Data pre-processing — reshape, filter, merge, missing values, normalisation

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# ---------- i) Reshaping the data ----------
arr = np.arange(12)
print(arr.reshape(3, 4), "\n")

wide = pd.DataFrame({"Name": ["A", "B"], "Maths": [80, 90], "Physics": [70, 85]})
long = wide.melt(id_vars="Name", var_name="Subject", value_name="Marks")     # wide -> long
print(long, "\n")
print(long.pivot(index="Name", columns="Subject", values="Marks"), "\n")       # long -> wide
print(wide.T, "\n")                                                            # transpose

# ---------- ii) Filtering ----------
df = pd.DataFrame({"Name": ["Asha", "Ravi", "Neha", "Karan", "Meera", "Omkar"],
                   "Age": [23, 31, np.nan, 28, 35, 24],
                   "City": ["Pune", "Mumbai", "Pune", "Delhi", np.nan, "Pune"],
                   "Salary": [40000, 65000, 52000, np.nan, 80000, 38000]})
print(df[df["Age"] > 25])                                   # one condition
print(df[(df["City"] == "Pune") & (df["Salary"] > 39000)])  # two conditions
print(df[df["City"].isin(["Pune", "Delhi"])])
print(df.query("Salary > 50000"), "\n")

# ---------- iii) Merging ----------
emp = pd.DataFrame({"id": [1, 2, 3, 4], "name": ["A", "B", "C", "D"]})
dept = pd.DataFrame({"id": [1, 2, 3, 5], "dept": ["HR", "IT", "Sales", "Ops"]})
print(pd.merge(emp, dept, on="id", how="inner"))     # only matching ids
print(pd.merge(emp, dept, on="id", how="left"))      # all rows of emp
print(pd.merge(emp, dept, on="id", how="outer"))     # all rows of both
print(pd.concat([emp, emp], ignore_index=True), "\n")  # stacking rows

# ---------- iv) Missing values ----------
print(df.isnull().sum(), "\n")
d1 = df.dropna()                                     # drop rows with any NaN
d2 = df.dropna(subset=["Age"])                       # drop only where Age is NaN
d3 = df.copy()
d3["Age"] = d3["Age"].fillna(d3["Age"].mean())       # numeric -> mean (or median)
d3["Salary"] = d3["Salary"].fillna(d3["Salary"].median())
d3["City"] = d3["City"].fillna(d3["City"].mode()[0]) # categorical -> mode
print(d3, "\n")

# ---------- v) Feature normalisation ----------
num = d3[["Age", "Salary"]]
minmax = MinMaxScaler().fit_transform(num)           # (x-min)/(max-min)  -> range [0,1]
zscore = StandardScaler().fit_transform(num)         # (x-mean)/std       -> mean 0, std 1
print("Min-Max:\n", pd.DataFrame(minmax, columns=["Age", "Salary"]).round(3))
print("Standard (z-score):\n", pd.DataFrame(zscore, columns=["Age", "Salary"]).round(3))

# by hand
manual = (num - num.min()) / (num.max() - num.min())
print("Manual min-max:\n", manual.round(3))
```

---

## Viva one-liners

- **Mean vs median vs mode:** average / middle value / most frequent; median is robust to outliers.
- **Population vs sample variance:** divide by *n* vs *n−1* (Bessel's correction). `statistics.variance` and pandas `.var()` use sample; `np.var` defaults to population (`ddof=0`).
- **`np.linalg.det` vs `scipy.linalg.det`:** same result; SciPy's `linalg` is a superset with more routines.
- **Eigenvector:** `A·v = λ·v`; columns of the returned array are the eigenvectors.
- **Series vs ndarray:** a Series is a 1-D array with a labelled index and can hold mixed/NaN data.
- **Min-max vs standardisation:** min-max squeezes to [0,1] (sensitive to outliers); z-score gives mean 0 / std 1.
- **Handling missing values:** drop rows, or impute (mean/median for numeric, mode for categorical).
- **`merge` how=:** `inner` (matching only), `left`, `right`, `outer` (everything).
