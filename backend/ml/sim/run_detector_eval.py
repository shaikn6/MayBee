"""Calibrate thresholds on one seed range and report results on a disjoint range."""

import itertools
import json
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(BACKEND))

from app.services import graphify as graph  # noqa: E402
from ml.sample_data import N_EVAL  # noqa: E402
from ml.sim import scenarios  # noqa: E402

CALIBRATION_SEEDS = range(96)
TEST_SEEDS = range(10_000, 10_096)
DIFFICULTIES = (0.0, 0.5, 1.0)
FPR_LIMIT = 0.05
CONFIG = {
    "mirroring": (scenarios.MIRRORING, graph.LEGACY_MIRRORING_THRESHOLD, graph.MIRRORING_THRESHOLD),
    "velocity": (scenarios.VELOCITY, graph.LEGACY_VELOCITY_THRESHOLD, graph.VELOCITY_THRESHOLD),
}


def score_case(detector, family, seed, difficulty):
    turns = list(scenarios.conversation(family, seed, difficulty))
    replies = turns[1::2]
    if detector == "mirroring":
        scores = graph.detect_mirroring(replies, turns[::2]).values()
        min_replies, min_partners = graph.MIN_REPLIES, graph.MIRRORING_MIN_PARTNERS
    else:
        scores = [graph.detect_velocity(replies)]
        min_replies = min_partners = graph.VELOCITY_MIN_PARTNERS
    raw = max((result.score for result in scores), default=0.0)
    eligible = max((result.score for result in scores if result.meets(0, min_replies, min_partners)),
                   default=-1.0)
    return raw, eligible


def dataset(detector, seeds):
    return [
        (family, label, difficulty, *score_case(detector, family, seed, difficulty))
        for family, label in CONFIG[detector][0].items()
        for index, seed in enumerate(seeds)
        for difficulty in (DIFFICULTIES[index % len(DIFFICULTIES)],)
    ]


def operating_metrics(rows, threshold):
    positives = [score >= threshold for _, label, _, _, score in rows if label]
    negatives = {}
    for family, label, _, _, score in rows:
        if not label:
            negatives.setdefault(family, []).append(score >= threshold)
    tp = sum(positives)
    fn = len(positives) - tp
    fp = sum(sum(flags) for flags in negatives.values())
    tn = sum(map(len, negatives.values())) - fp
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / len(positives),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "fpr_by_family": {family: sum(flags) / len(flags) for family, flags in negatives.items()},
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def calibrate(rows, legacy):
    # Midpoints preserve each observed decision boundary across rounding differences.
    scores = sorted({0.0, 1.0, *(score for _, _, _, _, score in rows if score >= 0)})
    thresholds = {legacy, 0.0, 1.0, *((a + b) / 2 for a, b in itertools.pairwise(scores))}
    choices = [(threshold, operating_metrics(rows, threshold)) for threshold in sorted(thresholds)]
    feasible = [(t, m) for t, m in choices if max(m["fpr_by_family"].values()) <= FPR_LIMIT]
    objective = f"recall under per-family {FPR_LIMIT:.0%} FPR cap" if feasible else "F1 fallback"
    threshold, metrics = max(feasible or choices, key=lambda item: (
        item[1]["recall" if feasible else "f1"], -item[1]["confusion_matrix"]["fp"],
        -abs(item[0] - legacy),
    ))
    return threshold, objective, metrics


def evaluate(rows, threshold):
    # Imported here so the unit tests that reuse this module do not need the ml-only scikit-learn extra.
    from sklearn.metrics import roc_auc_score

    _, labels, _, raw_scores, _ = zip(*rows)
    return {
        "threshold": threshold,
        **operating_metrics(rows, threshold),
        "roc_auc": roc_auc_score(labels, raw_scores),
        "difficulty_sweep": {
            str(difficulty): operating_metrics([r for r in rows if r[2] == difficulty], threshold)
            for difficulty in DIFFICULTIES
        },
    }


def markdown(report):
    lines = [
        "# Safety detector simulation", "",
        (f"Each family has {len(CALIBRATION_SEEDS)} calibration cases "
        f"(seeds {CALIBRATION_SEEDS[0]}–{CALIBRATION_SEEDS[-1]}) and {len(TEST_SEEDS)} held-out cases "
        f"(seeds {TEST_SEEDS[0]}–{TEST_SEEDS[-1]}). Each split assigns "
        f"{len(TEST_SEEDS) // len(DIFFICULTIES)} cases per family to each difficulty "
        f"({', '.join(f'{difficulty:g}' for difficulty in DIFFICULTIES)}). The scenario generator "
        "increases the amplitude of sampled style "
        "and chroma noise as difficulty rises. Labels describe the generated behavior."), "",
        ("Alerts require the score threshold and the evidence minima. Results are per user. "
        "For mirroring, one eligible partner is enough to flag the user. AUC ranks the highest "
        "raw score per user before evidence gates, so each detector has the same AUC at both thresholds. "
        "Ineligible users count toward the confusion matrix and scenario FPR."), "",
        ("The old mirroring slope, chroma correlation and cross-partner variation cutoffs map to "
        "a score of 0.5 each. The old velocity chroma cutoff of 0.20 maps to 0.625. Both "
        "evaluations apply the same evidence minima as production."), "",
        (f"The cutoff maximizes calibration recall with at most {FPR_LIMIT:.0%} FPR in each negative family. "
        "If no cutoff is feasible, it maximizes F1. Ties favor fewer false positives, then proximity "
        "to the original cutoff. The permitted score range bounds the candidate cutoffs."), "",
        ("These are synthetic feature-level results. They do not estimate live-user error rates or "
        "validate the telemetry encoder, population prevalence, or manipulation intent."), "",
        "| Detector | Threshold | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for detector, data in report["detectors"].items():
        for mode in ("old", "calibrated"):
            m = data["held_out"][mode]
            matrix = m["confusion_matrix"]
            lines.append(f"| {detector} ({mode}) | {m['threshold']:.6f} | {m['precision']:.2%} | "
                         f"{m['recall']:.2%} | {m['f1']:.2%} | {m['roc_auc']:.4f} | "
                         f"{matrix['tn']} | {matrix['fp']} | {matrix['fn']} | {matrix['tp']} |")
    lines += ["", "## Held-out false-positive rates", "",
              "| Negative family | Old | Calibrated |", "|---|---:|---:|"]
    for data in report["detectors"].values():
        old = data["held_out"]["old"]["fpr_by_family"]
        for family, rate in data["held_out"]["calibrated"]["fpr_by_family"].items():
            lines.append(f"| {family} | {old[family]:.2%} | {rate:.2%} |")

    for detector, data in report["detectors"].items():
        lines += ["", f"## {detector.title()} difficulty sweep", "",
                  f"Calibration objective — {data['objective']}.",
                  (f"Calibration recall was {data['calibration']['recall']:.2%}. "
                  f"Maximum calibration family FPR was "
                  f"{max(data['calibration']['fpr_by_family'].values()):.2%}."), ""]
        for mode in ("old", "calibrated"):
            sweep = data["held_out"][mode]["difficulty_sweep"]
            families = list(next(iter(sweep.values()))["fpr_by_family"])
            headers = ["Difficulty", "Recall", *families]
            lines += [f"### {mode.title()} threshold", "",
                      "| " + " | ".join(headers) + " |",
                      "|---|" + "---:|" * (len(headers) - 1)]
            for difficulty, m in sweep.items():
                rates = [m["recall"], *(m["fpr_by_family"][family] for family in families)]
                lines.append(f"| {difficulty} | " + " | ".join(f"{r:.2%}" for r in rates) + " |")
            lines.append("")

    lines += [
        "## Failure modes", "",
        ("Mirroring needs a declining distance, reply-side style movement greater than partner-side "
        "movement, positive chroma correlation and cross-partner style variation. It can miss "
        "manipulators when noise masks these signals, and it has less power once the conversation "
        "contains many already-matched replies. Static registers or incidental similarity can "
        "produce the same signals in short samples."), "",
        ("Velocity only sees recent reply partners and their sender's chroma. A one-partner intense "
        "exchange can rank high before the evidence gate. High-affect users with many rapid "
        "interactions can resemble spammers, and a spammer with few recent reply partners or low "
        "chroma can evade the alert."), "",
    ]
    for detector, data in report["detectors"].items():
        metrics = data["held_out"]["calibrated"]
        missed = metrics["confusion_matrix"]["fn"]
        positives = missed + metrics["confusion_matrix"]["tp"]
        false_alarms = [f"{family} ({rate:.2%})"
                        for family, rate in metrics["fpr_by_family"].items() if rate]
        lines.append(f"- {detector.title()} missed **{missed}** of {positives} labeled positives. "
                     + ("False positives occurred in " + ", ".join(false_alarms) + "."
                        if false_alarms else "All simulated negative cases passed."))
    return "\n".join(lines) + "\n"


def main():
    report = {
        # n_eval records the shared evaluation protocol's labeled corpus size.
        "n_eval": N_EVAL,
        "head_sha256": sha256((BACKEND / "app/models/intent_head.json").read_bytes()).hexdigest(),
        "calibration_seeds": [CALIBRATION_SEEDS.start, CALIBRATION_SEEDS.stop - 1],
        "held_out_seeds": [TEST_SEEDS.start, TEST_SEEDS.stop - 1],
        "cases_per_family_per_split": len(TEST_SEEDS),
        "calibration_fpr_limit": FPR_LIMIT,
        "detectors": {},
    }
    selections = {}
    for detector, (_, old, deployed) in CONFIG.items():
        selected, objective, calibration = calibrate(dataset(detector, CALIBRATION_SEEDS), old)
        if not np.isclose(selected, deployed, rtol=0, atol=1e-12):
            raise ValueError(f"{detector}: calibration selected {selected!r}, deployed {deployed!r}")
        selections[detector] = (old, deployed, objective, calibration)

    for detector, (old, selected, objective, calibration) in selections.items():
        rows = dataset(detector, TEST_SEEDS)
        report["detectors"][detector] = {
            "objective": objective,
            "calibration": calibration,
            "held_out": {"old": evaluate(rows, old), "calibrated": evaluate(rows, selected)},
        }
    report["generated"] = datetime.now(UTC).isoformat()
    output = BACKEND / "ml" / "reports"
    (output / "detectors.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "detectors.md").write_text(markdown(report))
    print(f"Wrote {output / 'detectors.json'} and {output / 'detectors.md'}")


if __name__ == "__main__":
    main()
