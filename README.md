# PySpark Text Classification — Spark ML vs scikit-learn

A text-classification pipeline that sorts customer support tickets into
**billing / technical / account / shipping**, built twice on the *same*
generated data and the *same* deterministic train/test split:

- **Spark engine** — a Spark ML pipeline: `Tokenizer → StopWordsRemover →
  HashingTF → IDF → LogisticRegression`
- **Local engine** — scikit-learn `TfidfVectorizer → LogisticRegression`

Running both side by side shows the Spark ML workflow mirrors the familiar
sklearn one — and that the two agree closely when the data, split and model
family are held constant.

## What it demonstrates

- Spark ML `Pipeline` composition with feature transformers and an estimator
- TF-IDF feature engineering in both distributed (HashingTF + IDF) and
  single-node (TfidfVectorizer) form
- Honest evaluation: identical split for both engines, accuracy + macro F1
  reported for each, plus the gap between them
- A deterministic synthetic dataset generated in code (seeded) — templates
  per class, no real customer data

## Tech stack

Python · PySpark (Spark ML) · scikit-learn · Java 11/17 (Spark engine only)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run the demo

```bash
python demo.py              # both engines
python demo.py --engine local
python demo.py --engine spark
```

Sample output (verified run):

```
=== Support-ticket classification — engine comparison ===
local (scikit-learn TF-IDF + LogisticRegression)
  train=256  test=64  accuracy=1.0000  F1=1.0000
spark (Spark ML Tokenizer -> TF-IDF -> LogisticRegression)
  train=256  test=64  accuracy=1.0000  F1=1.0000
Accuracy gap between engines: 0.0000
```

(Exact numbers from the verified run are reported with the project; the
template-generated tickets carry strong class vocabulary, so both engines
score at or near the top of the scale.)

## Project structure

```
data_gen.py           deterministic ticket generator + shared split
classifier_local.py   scikit-learn TF-IDF + LogisticRegression
classifier_spark.py   Spark ML pipeline (Tokenizer -> TF-IDF -> LogReg)
demo.py               runs both engines and compares metrics
```

## Skills demonstrated

PySpark / Spark ML pipelines · text feature engineering (TF-IDF) ·
classification evaluation · distributed-vs-local engine parity · synthetic
dataset design
