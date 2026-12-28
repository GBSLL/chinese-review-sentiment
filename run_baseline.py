import argparse
import csv
import hashlib
import json
import platform
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
SEED = 42
SAMPLE_SIZE = 6000
ALPHAS = (0.1, 0.5, 1.0)
LABELS = [0, 1]
TFIDF_PARAMS = {
    "analyzer": "char",
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 5000,
    "sublinear_tf": False,
    "norm": "l2",
}


def load_reviews(path):
    groups = {}
    counts = Counter()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if not {"cat", "label", "review"}.issubset(reader.fieldnames or []):
            raise ValueError("Expected CSV columns: cat, label, review")
        for row_id, row in enumerate(reader, start=1):
            counts["raw"] += 1
            label = row["label"]
            if label not in {"0", "1"} or row["review"] is None:
                raise ValueError(f"Invalid label or missing review field at record {row_id}")
            review = " ".join(unicodedata.normalize("NFKC", row["review"]).split())
            if not review:
                counts["empty"] += 1
                continue
            groups.setdefault(review, []).append((row_id, int(label)))

    rows = []
    for review, occurrences in groups.items():
        row_id, label = occurrences[0]
        if any(other_label != label for _, other_label in occurrences):
            counts["conflicting"] += len(occurrences)
            continue
        counts["duplicate"] += len(occurrences) - 1
        rows.append((row_id, label, review))
    # Match the ordering used during the Day 2 split check.
    rows.sort(key=lambda row: (row[1], row[0]))
    counts["clean"] = len(rows)
    return rows, dict(counts)


def split_reviews(rows):
    sampled, _ = train_test_split(
        rows, train_size=SAMPLE_SIZE, stratify=[row[1] for row in rows], random_state=SEED
    )
    train, held_out = train_test_split(
        sampled, train_size=0.70, stratify=[row[1] for row in sampled], random_state=SEED
    )
    validation, test = train_test_split(
        held_out, train_size=0.50, stratify=[row[1] for row in held_out], random_state=SEED
    )
    return {"train": train, "validation": validation, "test": test}


def evaluate_baseline(train, validation):
    train_texts = [row[2] for row in train]
    train_labels = [row[1] for row in train]
    validation_texts = [row[2] for row in validation]
    validation_labels = [row[1] for row in validation]
    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)

    with threadpool_limits(limits=1):
        start = perf_counter()
        train_features = vectorizer.fit_transform(train_texts)
        vectorizer_seconds = perf_counter() - start
        validation_features = vectorizer.transform(validation_texts)

        candidates = []
        for alpha in ALPHAS:
            model = MultinomialNB(alpha=alpha)
            start = perf_counter()
            model.fit(train_features, train_labels)
            fit_seconds = perf_counter() - start
            predictions = model.predict(validation_features)
            report = classification_report(
                validation_labels, predictions, labels=LABELS, output_dict=True, zero_division=0
            )
            metrics = {
                "alpha": alpha,
                "accuracy": accuracy_score(validation_labels, predictions),
                "macro_f1": report["macro avg"]["f1-score"],
                "negative_recall": report["0"]["recall"],
                "model_fit_seconds": fit_seconds,
            }
            candidates.append((metrics, model, report, predictions))

        # max keeps the first candidate in case of an exact tie.
        best_metrics, best_model, report, predictions = max(
            candidates, key=lambda candidate: candidate[0]["macro_f1"]
        )
        best_model.predict(vectorizer.transform(validation_texts))
        prediction_times = []
        for _ in range(5):
            start = perf_counter()
            best_model.predict(vectorizer.transform(validation_texts))
            prediction_times.append(perf_counter() - start)

    return {
        "parameters": {"tfidf": TFIDF_PARAMS, "classifier": "MultinomialNB", "alphas": ALPHAS},
        "features": train_features.shape[1],
        "selection": "Highest validation macro F1; first alpha wins an exact tie",
        "validation_candidates": [candidate[0] for candidate in candidates],
        "selected_validation_result": {
            **best_metrics,
            "label_order": LABELS,
            "confusion_matrix": confusion_matrix(validation_labels, predictions, labels=LABELS).tolist(),
            "classification_report": report,
            "vectorizer_fit_transform_seconds": vectorizer_seconds,
            "batch_prediction_median_seconds_including_transform": median(prediction_times),
            "batch_prediction_seconds_including_transform": prediction_times,
        },
    }


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Prepare the data and run a validation-only baseline.")
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "online_shopping_10_cats.csv")
    parser.add_argument("--split-output", type=Path, default=ROOT / "data" / "split_seed42.json")
    parser.add_argument("--result-output", type=Path, default=ROOT / "results" / "day3_baseline.json")
    args = parser.parse_args()

    with args.csv.open("rb") as file:
        csv_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    rows, counts = load_reviews(args.csv)
    splits = split_reviews(rows)
    split_details = {
        "seed": SEED,
        "sample_size": SAMPLE_SIZE,
        "source_csv_sha256": csv_sha256,
    }
    save_json(args.split_output, {
        **split_details,
        "row_id_definition": "1-based CSV data record index, excluding header",
        "splits": {name: [row[0] for row in group] for name, group in splits.items()},
    })
    outcome = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "numerical_thread_limit": 1,
        },
        "csv": args.csv.name,
        "cleaning": counts,
        "data_split": {
            **split_details,
            "counts": {name: dict(Counter(row[1] for row in group)) for name, group in splits.items()},
        },
        **evaluate_baseline(splits["train"], splits["validation"]),
        "test_evaluated": False,
    }
    save_json(args.result_output, outcome)
    selected = outcome["selected_validation_result"]
    print(f"Validation macro F1: {selected['macro_f1']:.4f} (alpha={selected['alpha']})")
    print(f"Saved split indices: {args.split_output}")
    print(f"Saved validation results: {args.result_output}")


if __name__ == "__main__":
    main()
