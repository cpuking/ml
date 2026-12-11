# ML Practicals — Lab Book

All practical questions from `All_Pract_Assignments_ML.pdf`, sorted **topic-wise**. Each section is a markdown file with the
question, the full runnable code, expected output and the viva points — written so you can read it in the terminal with `curl`.

## Index

| Section | Topic | File | Questions |
|---|---|---|---|
| I | Neural Networks (Keras) | [section1_neural_networks.md](section1_neural_networks.md) | AND, OR, XOR, NAND/NOR, Iris, Diabetes, Heart |
| II | Concept Learning | [section2_concept_learning.md](section2_concept_learning.md) | Find-S, Candidate Elimination / List-Then-Eliminate |
| III | Naive Bayes | [section3_naive_bayes.md](section3_naive_bayes.md) | Multinomial NB (text), NB optimal (student performance), NB on Weather.csv |
| IV | Random Forest | [section4_random_forest.md](section4_random_forest.md) | MNIST, Mental health, Customer purchase |
| V | k-NN | [section5_knn.md](section5_knn.md) | Sugar (k=3), Brightness/Saturation, Iris, StudentResult |

## Read in the terminal (curl)

```bash
BASE=https://raw.githubusercontent.com/cpuking/ML/main

curl -s $BASE/README.md                      # this index
curl -s $BASE/section1_neural_networks.md    # Neural networks
curl -s $BASE/section2_concept_learning.md   # Find-S / Candidate Elimination
curl -s $BASE/section3_naive_bayes.md        # Naive Bayes
curl -s $BASE/section4_random_forest.md      # Random Forest
curl -s $BASE/section5_knn.md                # k-NN

# long file? page through it
curl -s $BASE/section3_naive_bayes.md | less
```

### Extract only the code from a section into a .py file

```bash
curl -s $BASE/section5_knn.md | awk '/^```python/{f=1;next} /^```/{f=0} f' > knn_all.py
```
(this joins every code block of the file — better to copy one question's block at a time)

## Setup (Ubuntu)

```bash
sudo apt install python3-pip
pip install numpy pandas scikit-learn matplotlib tensorflow
```

Datasets: download the Drive folder from the PDF
(`https://drive.google.com/drive/folders/1Z1g9uuUF3-5dgglG7F0HWzQAS03EbuoZ`) and put the CSVs in the folder where you run Python:

`diabetes.csv`, `heart.csv`, `enjoysports.csv`, `multinomial_naive_bayes_text_dataset for slip.csv`,
`naive_bayes_student_performance_dataset.csv`, `Weather.csv`, `RF_MentalHealthdata.csv`, `CustomerPurchase.csv`, `StudentResult.csv`.
Iris and MNIST are loaded by the code itself.

## Exam-day notes

- The scripts **print the column names** first and assume the **last column is the target** — if your CSV differs, change the one `TARGET` / `LABEL` line near the top of that script.
- NN tuning loops (Section I e/f/g) run 27 models — about 2 minutes on a laptop. Reduce the lists in `tune()` if you're short on time.
- PDF items **Section I (h)** says "comment on inability" — NAND/NOR *are* linearly separable, the comment is explained in section 1.
- Section V Q1: the PDF does not state the query patient; the code assumes BMI = 43.6, Age = 40 — change `query` to what your paper says.
- Section V Q2: the PDF does not state k; code shows k = 3 (answer: Red) and k = 5 (also Red).
