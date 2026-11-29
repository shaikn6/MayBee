"""Compare cached embedding models using five-fold CV on the training rows."""
from itertools import product

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from train import HERE, MODEL, fit_head, training_embeddings, training_rows

from app.services.intent_classifier import INTENT_LABELS, labels_from_probabilities

MODELS = (
    MODEL,
    "BAAI/bge-base-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
    "nomic-ai/nomic-embed-text-v1.5",
    "snowflake/snowflake-arctic-embed-m",
)
CS = (0.3, 1, 3, 10, 30)
CLASS_WEIGHTS = ("balanced", None)
THRESHOLDS = (None, *tuple(i / 100 for i in range(20, 61, 5)))
REPORTED_CLASSES = ("deflection", "vulnerability", "other")


def compare(model_name, x, y, folds):
    results = []
    labels = sorted(INTENT_LABELS)
    indices = [labels.index(label) for label in REPORTED_CLASSES]
    for c, weight in product(CS, CLASS_WEIGHTS):
        scores = {threshold: [] for threshold in THRESHOLDS}
        for fit, validation in folds:
            head = fit_head(x[fit], y[fit], c, weight)
            probabilities = head.predict_proba(x[validation])
            for threshold in THRESHOLDS:
                pred = labels_from_probabilities(probabilities, head.classes_, threshold)
                per_class = f1_score(y[validation], pred, labels=labels,
                                     average=None, zero_division=0)
                scores[threshold].append((per_class.mean(), accuracy_score(y[validation], pred),
                                          *per_class[indices]))
        for threshold, fold_scores in scores.items():
            results.append((model_name, c, weight, threshold, *np.mean(fold_scores, axis=0)))
    return results


def macro_f1(row):
    return row[4]


def table(rows):
    lines = [
        "| Model | C | Class weight | Threshold | Macro-F1 | Accuracy | Deflection F1 | Vulnerability F1 | Other F1 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, c, weight, threshold, *scores in rows:
        rule = "off" if threshold is None else f"{threshold:.2f}"
        cells = [model, f"{c:g}", weight or "none", rule, *(f"{score:.6f}" for score in scores)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    texts, y = training_rows()
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(texts, y))
    results = []
    with threadpool_limits(limits=2):
        for model in MODELS:
            rows = compare(model, training_embeddings(model, texts), y, folds)
            results.extend(rows)
            print(f"Best for {model}: {max(rows, key=macro_f1)}", flush=True)

        # Choose the pair using the ordinary classifier grid, then test abstention
        # on the concatenation using exactly the same folds and threshold grid.
        best_singles = [max((row for row in results if row[0] == model and row[3] is None),
                            key=macro_f1) for model in MODELS]
        pair = "+".join(row[0] for row in sorted(best_singles, key=macro_f1, reverse=True)[:2])
        results.extend(compare(pair, training_embeddings(pair, texts), y, folds))

    baseline = [row for row in results if row[3] is None]
    abstaining = [row for row in results if row[3] is not None]
    best_plain = max(baseline, key=macro_f1)
    best_abstain = max(abstaining, key=macro_f1)
    winner = max([best_plain, best_abstain], key=macro_f1)
    delta = macro_f1(best_abstain) - macro_f1(best_plain)
    matched = next(row for row in baseline if row[:3] == best_abstain[:3])
    matched_delta = macro_f1(best_abstain) - macro_f1(matched)
    threshold_arg = "" if winner[3] is None else f" --abstain-threshold {winner[3]:g}"
    command = (f'.venv/bin/python ml/train.py --model "{winner[0]}" --C {winner[1]:g}'
               f" --class-weight {winner[2] or 'none'}{threshold_arg}")
    report = HERE / "reports" / "model_selection.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text(
        "# Intent head model selection\n\n"
        "Mean metrics over five shuffled stratified folds (seed 42) on all 3,600 labeled training rows. "
        "The concatenation uses the two models with highest macro-F1 before abstention. Its component "
        "vectors are concatenated directly. Logistic regression probabilities use temperature 1. "
        "Abstention overrides argmax with `other` when the largest non-other probability is below "
        "the threshold. Ties between the best rules favor ordinary argmax.\n\n"
        "## Selected configuration\n\n"
        + table([winner]) + f"\n\n```sh\n{command}\n```\n\n"
        "## Abstention comparison\n\n"
        + table([best_plain, best_abstain, matched])
        + f"\n\nBest threshold minus best ordinary argmax macro-F1 was {delta:+.6f}. "
        f"At the same model, C, and class weight the threshold changed macro-F1 by {matched_delta:+.6f}.\n\n"
        "## Ordinary argmax grid\n\n" + table(baseline)
        + "\n\n## Abstention grid\n\n" + table(abstaining) + "\n"
    )
    print(f"Selected {winner}\n{command}\nReport written to {report}")


if __name__ == "__main__":
    main()
