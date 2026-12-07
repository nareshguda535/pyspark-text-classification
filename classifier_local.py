"""Local engine: scikit-learn TF-IDF + LogisticRegression on the same data
and the same deterministic split as the Spark engine."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from data_gen import generate, split


def run() -> dict:
    rows = generate()
    train, test = split(rows)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    x_train = vectorizer.fit_transform(r["text"] for r in train)
    x_test = vectorizer.transform(r["text"] for r in test)
    model = LogisticRegression(max_iter=1000)
    model.fit(x_train, [r["label"] for r in train])
    pred = model.predict(x_test)
    y_true = [r["label"] for r in test]
    return {
        "engine": "local (scikit-learn TF-IDF + LogisticRegression)",
        "train": len(train),
        "test": len(test),
        "accuracy": accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, average="macro"),
    }


if __name__ == "__main__":
    print(run())
