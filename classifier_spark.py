"""Spark engine: a Spark ML pipeline — Tokenizer -> StopWordsRemover ->
HashingTF -> IDF -> LogisticRegression — trained on the same generated data
and the same deterministic split as the local engine.

The generated rows are handed to Spark as CSV files and read back with
`spark.read.csv`, so the whole job runs on the JVM side of Spark (the ML
pipeline and evaluators are JVM implementations).
"""
from __future__ import annotations

import csv
import os
import sys
import tempfile
from pathlib import Path

from data_gen import CLASSES, generate, split

# If Python workers are ever needed, pin them to this interpreter so they
# can import pyspark when running from a virtualenv.
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)


def _write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["text", "label"])
        for r in rows:
            writer.writerow([r["text"], r["label"]])


def run() -> dict:
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator
    from pyspark.ml.feature import IDF, HashingTF, StopWordsRemover, StringIndexer, Tokenizer
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName("pyspark-text-classification")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        rows = generate()
        train, test = split(rows)
        with tempfile.TemporaryDirectory() as tmp:
            train_csv = Path(tmp) / "train.csv"
            test_csv = Path(tmp) / "test.csv"
            _write_csv(train, train_csv)
            _write_csv(test, test_csv)
            train_df = spark.read.csv(str(train_csv), header=True)
            test_df = spark.read.csv(str(test_csv), header=True)

            indexer = StringIndexer(inputCol="label", outputCol="label_idx")
            tokenizer = Tokenizer(inputCol="text", outputCol="words")
            remover = StopWordsRemover(inputCol="words", outputCol="filtered")
            hashing_tf = HashingTF(inputCol="filtered", outputCol="raw_features", numFeatures=4096)
            idf = IDF(inputCol="raw_features", outputCol="features")
            lr = LogisticRegression(maxIter=100, featuresCol="features", labelCol="label_idx")
            pipeline = Pipeline(stages=[indexer, tokenizer, remover, hashing_tf, idf, lr])

            model = pipeline.fit(train_df)
            predictions = model.transform(test_df)
            acc = MulticlassClassificationEvaluator(
                labelCol="label_idx", predictionCol="prediction", metricName="accuracy"
            ).evaluate(predictions)
            f1 = MulticlassClassificationEvaluator(
                labelCol="label_idx", predictionCol="prediction", metricName="weightedFMeasure"
            ).evaluate(predictions)
        return {
            "engine": "spark (Spark ML Tokenizer -> TF-IDF -> LogisticRegression)",
            "train": len(train),
            "test": len(test),
            "accuracy": acc,
            "f1": f1,
            "classes": CLASSES,
        }
    finally:
        spark.stop()


if __name__ == "__main__":
    print(run())
