# SECTION II — Concept Learning (Find-S, Candidate Elimination / List-Then-Eliminate)

```bash
pip install pandas numpy
```

Dataset: `enjoysports.csv` (or `enjoy sports.txt`) from the Drive folder. Last column = target (Yes/No).
If the file is missing, the code below falls back to the standard EnjoySport table so it still runs.

Standard data (for reference / writing in the answer sheet):

| Sky | AirTemp | Humidity | Wind | Water | Forecast | EnjoySport |
|---|---|---|---|---|---|---|
| Sunny | Warm | Normal | Strong | Warm | Same | Yes |
| Sunny | Warm | High | Strong | Warm | Same | Yes |
| Rainy | Cold | High | Strong | Warm | Change | No |
| Sunny | Warm | High | Strong | Cool | Change | Yes |

---

## Common loader (top of file for a and b)

```python
import pandas as pd, itertools, io

FALLBACK = """Sky,AirTemp,Humidity,Wind,Water,Forecast,EnjoySport
Sunny,Warm,Normal,Strong,Warm,Same,Yes
Sunny,Warm,High,Strong,Warm,Same,Yes
Rainy,Cold,High,Strong,Warm,Change,No
Sunny,Warm,High,Strong,Cool,Change,Yes
"""

def load(path="enjoysports.csv"):
    try:
        df = pd.read_csv(path)
        if df.shape[1] < 2:                        # e.g. tab/space separated .txt
            df = pd.read_csv(path, sep=r"\s+|\t", engine="python")
    except FileNotFoundError:
        print("File not found -> using standard EnjoySport data")
        df = pd.read_csv(io.StringIO(FALLBACK))
    df = df.apply(lambda c: c if pd.api.types.is_numeric_dtype(c) else c.astype(str).str.strip())
    X = df.iloc[:, :-1].values.tolist()
    y = [str(v).lower() in ("yes", "true", "1", "y") for v in df.iloc[:, -1]]
    return df, X, y
```

---

## a) Find-S

Idea: start with the **most specific** hypothesis `<0,0,0,0,0,0>`; for every **positive** example, generalise
only the attributes that differ to `?`. **Negative examples are ignored.**

```python
df, X, y = load()
print(df, "\n")

n = len(X[0])
h = ["0"] * n                                   # most specific hypothesis
print("Initial h:", h)

for i, (x, label) in enumerate(zip(X, y), 1):
    if label:                                   # only positive examples
        for j in range(n):
            if h[j] == "0":
                h[j] = x[j]
            elif h[j] != x[j]:
                h[j] = "?"
    print(f"After example {i} ({'+' if label else '-'}): {h}")

print("\nFinal hypothesis (Find-S):", h)
```

Expected final (standard data): `['Sunny', 'Warm', '?', 'Strong', '?', '?']`

---

## b) Candidate Elimination  +  List-Then-Eliminate

### b1) Candidate Elimination (maintains S = specific boundary and G = general boundary)

```python
df, X, y = load()
n = len(X[0])
domains = [sorted({x[j] for x in X}) for j in range(n)]     # possible values per attribute

def covers(h, x):                               # does hypothesis h classify x as positive?
    return all(a == "?" or a == b for a, b in zip(h, x))

def more_general(h1, h2):                       # h1 >= h2 ?
    return all(a == "?" or a == b or b == "0" for a, b in zip(h1, h2))

S = ["0"] * n
G = [["?"] * n]
print("S0 =", S, "\nG0 =", G, "\n")

for i, (x, label) in enumerate(zip(X, y), 1):
    if label:                                   # positive example
        G = [g for g in G if covers(g, x)]      # drop inconsistent general hypotheses
        for j in range(n):                      # minimally generalise S
            if S[j] == "0":
                S[j] = x[j]
            elif S[j] != x[j]:
                S[j] = "?"
    else:                                       # negative example
        newG = []
        for g in G:
            if not covers(g, x):
                newG.append(g)                  # already consistent, keep
                continue
            for j in range(n):                  # minimally specialise g
                if g[j] == "?":
                    for v in domains[j]:
                        if v != x[j]:
                            g2 = g.copy(); g2[j] = v
                            if more_general(g2, S):
                                newG.append(g2)
        # keep only the maximally general ones, remove duplicates
        uniq = []
        for g in newG:
            if g not in uniq:
                uniq.append(g)
        G = [g for g in uniq if not any(g != o and more_general(o, g) for o in uniq)]
    print(f"Example {i} ({'+' if label else '-'}) {x}")
    print("   S =", S)
    print("   G =", G)

print("\nFinal S:", S)
print("Final G:", G)
```

Expected (standard data):
`S = ['Sunny','Warm','?','Strong','?','?']`
`G = [['Sunny','?','?','?','?','?'], ['?','Warm','?','?','?','?']]`

### b2) List-Then-Eliminate (brute force version space)

List **every** possible hypothesis, then remove those inconsistent with any training example.
What remains = the version space (all hypotheses between S and G).

```python
df, X, y = load()
n = len(X[0])
domains = [sorted({x[j] for x in X}) + ["?"] for j in range(n)]

all_h = list(itertools.product(*domains))            # every conjunctive hypothesis
print("Total hypotheses listed:", len(all_h))

def covers(h, x):
    return all(a == "?" or a == b for a, b in zip(h, x))

version_space = [h for h in all_h
                 if all(covers(h, x) == label for x, label in zip(X, y))]

print("Hypotheses consistent with ALL examples:", len(version_space))
for h in version_space:
    print("  ", list(h))
```

Expected (standard data): 6 hypotheses in the version space:
`<Sunny,Warm,?,Strong,?,?>`, `<Sunny,?,?,Strong,?,?>`, `<Sunny,Warm,?,?,?,?>`,
`<?,Warm,?,Strong,?,?>`, `<Sunny,?,?,?,?,?>`, `<?,Warm,?,?,?,?>`

(The fully-specific "null" hypothesis is excluded here because it covers nothing, so it can't match the positives.)

---

## Viva one-liners

- **Find-S**: finds the most specific hypothesis consistent with positives; ignores negatives; returns only ONE hypothesis; can't tell if data is noisy.
- **Candidate Elimination**: returns the whole version space compactly via boundaries S and G; positives generalise S & prune G, negatives specialise G & prune S.
- **List-Then-Eliminate**: same output as CE but enumerates the whole hypothesis space, so it's only feasible for tiny spaces.
