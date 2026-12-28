import argparse
import csv
import hashlib
import json
import platform
import warnings
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from run_baseline import ALPHAS, LABELS, ROOT, SEED, TFIDF_PARAMS, load_reviews, save_json, split_reviews


SVM_C = (0.1, 1, 10)
NEGATION_TERMS = ("不是", "不好", "不太")
CONFIGURATIONS = (
    ("nb12", "NB 1-2", (1, 2), MultinomialNB(), [{"alpha": alpha} for alpha in ALPHAS]),
    ("svm12", "SVM 1-2", (1, 2), LinearSVC(random_state=SEED), [{"C": c} for c in SVM_C]),
    (
        "mlp12", "MLP 1-2", (1, 2),
        MLPClassifier(solver="adam", early_stopping=True, validation_fraction=0.1,
                      max_iter=100, n_iter_no_change=10, random_state=SEED),
        list(ParameterGrid({"hidden_layer_sizes": [(32,), (64,)], "alpha": [1e-4, 1e-3]})),
    ),
    ("svm1", "SVM 1", (1, 1), LinearSVC(random_state=SEED), [{"C": c} for c in SVM_C]),
)


def read_fixed_split(csv_path, split_path):
    rows, counts = load_reviews(csv_path)
    with csv_path.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    splits = split_reviews(rows)
    ids = {name: [row[0] for row in group] for name, group in splits.items()}
    if split_path.exists():
        saved = json.loads(split_path.read_text(encoding="utf-8"))
        if saved["source_csv_sha256"] != checksum or saved["splits"] != ids:
            raise ValueError("The input CSV or regenerated split differs from the saved Day 3 split.")
    split_checksum = hashlib.sha256(json.dumps(ids, sort_keys=True).encode("utf-8")).hexdigest()
    return splits, counts, checksum, split_checksum


def summarize(labels, predictions):
    report = classification_report(labels, predictions, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "negative_recall": report["0"]["recall"],
        "confusion_matrix": confusion_matrix(labels, predictions, labels=LABELS).tolist(),
        "classification_report": report,
    }


def tune(prototype, grid, train_features, train_labels, validation_features, validation_labels):
    candidates = []
    for params in grid:
        model = sklearn.base.clone(prototype).set_params(**params)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            start = perf_counter()
            model.fit(train_features, train_labels)
            seconds = perf_counter() - start
        convergence_warnings = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
        for item in caught:
            if not issubclass(item.category, ConvergenceWarning):
                warnings.showwarning(item.message, item.category, item.filename, item.lineno)
        metrics = summarize(validation_labels, model.predict(validation_features))
        record = {
            "parameters": params,
            "validation_macro_f1": metrics["macro_f1"],
            "validation_negative_recall": metrics["negative_recall"],
            "model_fit_seconds": seconds,
            "iterations": int(model.n_iter_) if hasattr(model, "n_iter_") else None,
            "convergence_warnings": convergence_warnings,
        }
        candidates.append((record, model))
    return candidates


def experiment(splits):
    _, train_labels, train_texts = zip(*splits["train"])
    _, validation_labels, validation_texts = zip(*splits["validation"])
    test_ids, test_labels, test_texts = zip(*splits["test"])
    vectorizers = {}
    all_candidates = {}
    selected_models = {}
    results = {}
    predictions_by_model = {}

    with threadpool_limits(limits=1):
        for key, name, ngrams, prototype, grid in CONFIGURATIONS:
            if ngrams not in vectorizers:
                params = {**TFIDF_PARAMS, "ngram_range": ngrams}
                vectorizer = TfidfVectorizer(**params)
                start = perf_counter()
                train_features = vectorizer.fit_transform(train_texts)
                vectorizer_seconds = perf_counter() - start
                validation_features = vectorizer.transform(validation_texts)
                vectorizers[ngrams] = (vectorizer, train_features, validation_features, vectorizer_seconds)
            _, train_features, validation_features, vectorizer_seconds = vectorizers[ngrams]
            candidates = tune(prototype, grid, train_features, train_labels, validation_features, validation_labels)
            all_candidates[key] = candidates
            selected, model = max(candidates, key=lambda item: item[0]["validation_macro_f1"])
            selected_models[key] = (model, ngrams)
            results[key] = {
                "name": name,
                "tfidf_parameters": {**TFIDF_PARAMS, "ngram_range": ngrams},
                "feature_count": train_features.shape[1],
                "vectorizer_fit_transform_seconds": vectorizer_seconds,
                "model_parameters": model.get_params(),
                "validation_candidates": [record for record, _ in candidates],
                "selected": selected,
            }
            print(f"{name}: validation macro F1={selected['validation_macro_f1']:.4f}, {selected['parameters']}", flush=True)

        # Match the bigram model's validation-selected C before evaluating any test samples.
        matched_c = results["svm12"]["selected"]["parameters"]["C"]
        matched_model = next(model for record, model in all_candidates["svm1"] if record["parameters"]["C"] == matched_c)
        for key, (model, ngrams) in selected_models.items():
            vectorizer = vectorizers[ngrams][0]
            predictions = model.predict(vectorizer.transform(test_texts))
            times = []
            for _ in range(5):
                start = perf_counter()
                model.predict(vectorizer.transform(test_texts))
                times.append(perf_counter() - start)
            predictions_by_model[key] = predictions
            results[key]["test"] = summarize(test_labels, predictions)
            results[key]["prediction_batch_seconds_including_transform"] = times
            results[key]["median_prediction_batch_seconds_including_transform"] = median(times)

        if results["svm1"]["selected"]["parameters"]["C"] == matched_c:
            matched_predictions = predictions_by_model["svm1"]
        else:
            matched_predictions = matched_model.predict(vectorizers[(1, 1)][0].transform(test_texts))

    predictions_by_model["svm1_matched_c"] = matched_predictions
    negation_mask = [any(term in text for term in NEGATION_TERMS) for text in test_texts]
    actual = np.array(test_labels)
    unigram_correct = matched_predictions == actual
    bigram_correct = predictions_by_model["svm12"] == actual
    paired = {
        "shared_c": matched_c,
        "unigram_test": summarize(test_labels, matched_predictions),
        "only_unigram_correct": int(np.sum(unigram_correct & ~bigram_correct)),
        "only_bigram_configuration_correct": int(np.sum(~unigram_correct & bigram_correct)),
        "negation_terms": NEGATION_TERMS,
        "negation_subset_count": sum(negation_mask),
        "negation_subset_errors": {
            key: int(np.sum((predictions != actual) & negation_mask))
            for key, predictions in predictions_by_model.items()
        },
    }
    prediction_rows = list(zip(test_ids, test_labels, negation_mask, *predictions_by_model.values()))
    return results, paired, predictions_by_model.keys(), prediction_rows


def save_figures(results, output):
    experiments = list(results.values())
    names = [result["name"] for result in experiments]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for offset, metric, label, color in (
        (-0.25, "macro_f1", "Macro F1", "#225c8b"),
        (0, "negative_recall", "Negative recall", "#21866d"),
        (0.25, "accuracy", "Accuracy", "#b76529"),
    ):
        bars = ax.bar(x + offset, [item["test"][metric] for item in experiments], 0.23, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1.12), ylabel="Score", title="Classification on the held-out test set (n = 900)")
    ax.legend(loc="lower center", ncols=3)
    fig.savefig(output / "test_metrics.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8, 7.5), layout="constrained")
    peak = max(max(map(max, result["test"]["confusion_matrix"])) for result in experiments)
    for ax, result in zip(axes.flat, experiments):
        ConfusionMatrixDisplay(np.array(result["test"]["confusion_matrix"]), display_labels=["Negative", "Positive"]).plot(
            ax=ax, colorbar=False, cmap="Blues", im_kw={"vmin": 0, "vmax": peak}, values_format="d"
        )
        ax.set_title(result["name"])
    fig.savefig(output / "test_confusion_matrices.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, values, title in (
        (axes[0], [result["selected"]["model_fit_seconds"] for result in experiments], "Classifier fit\n(excludes TF-IDF)"),
        (axes[1], [result["median_prediction_batch_seconds_including_transform"] for result in experiments],
         "Median test batch prediction\n(includes TF-IDF)"),
    ):
        bars = ax.barh(names, values, color="#225c8b")
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set(xlim=(0, max(values) * 1.24), xlabel="Seconds", title=title)
        ax.invert_yaxis()
    fig.savefig(output / "cpu_timings.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run the Day 4 model comparison and save figures.")
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "online_shopping_10_cats.csv")
    parser.add_argument("--split", type=Path, default=ROOT / "data" / "split_seed42.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "day4")
    args = parser.parse_args()
    splits, cleaning, csv_checksum, split_checksum = read_fixed_split(args.csv, args.split)
    results, paired, model_ids, prediction_rows = experiment(splits)
    save_json(args.output / "experiment.json", {
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "scikit_learn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "numerical_thread_limit": 1,
        },
        "dataset": {"csv_sha256": csv_checksum, "split_sha256": split_checksum, "seed": SEED,
                    "cleaning": cleaning, "split_sizes": {name: len(group) for name, group in splits.items()}},
        "protocol": {"label_order": LABELS, "validation_selection": "Maximum macro F1, first candidate on exact tie",
                     "refit_on_train_and_validation": False, "test_batch_timing_repeats": 5},
        "models": results,
        "matched_c_feature_comparison": paired,
    })
    with (args.output / "test_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["source_record", "label", "negation_term_present", *model_ids])
        writer.writerows(prediction_rows)
    save_figures(results, args.output)
    for result in results.values():
        print(f"{result['name']}: test macro F1={result['test']['macro_f1']:.4f}")
    print(f"Saved experiment results to {args.output}")


if __name__ == "__main__":
    main()
