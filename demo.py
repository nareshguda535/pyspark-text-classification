"""End-to-end demo: generate tickets, train BOTH engines on the same data
and split, and compare accuracy / F1.

    python demo.py            # local engine, then Spark engine (if available)
    python demo.py --engine local
    python demo.py --engine spark
"""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["both", "local", "spark"], default="both")
    args = parser.parse_args()

    results = []
    if args.engine in ("both", "local"):
        import classifier_local

        results.append(classifier_local.run())
    if args.engine in ("both", "spark"):
        try:
            import classifier_spark

            results.append(classifier_spark.run())
        except Exception as exc:  # Spark/JVM unavailable: report, don't crash.
            print(f"Spark engine unavailable ({type(exc).__name__}: {exc}); "
                  "local engine results above still stand.")

    print("\n=== Support-ticket classification — engine comparison ===")
    for r in results:
        print(f"{r['engine']}")
        print(f"  train={r['train']}  test={r['test']}  "
              f"accuracy={r['accuracy']:.4f}  F1={r['f1']:.4f}")
    if len(results) == 2:
        gap = abs(results[0]["accuracy"] - results[1]["accuracy"])
        print(f"Accuracy gap between engines: {gap:.4f} (expected: small — "
              "same data, same split, same model family)")
    print("Demo complete.")


if __name__ == "__main__":
    main()
