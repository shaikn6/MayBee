"""Enforce quality floors for the classifier and held-out detector evaluations."""

import json
import sys
from datetime import datetime
from hashlib import sha256
from pathlib import Path

REPORTS = Path(__file__).resolve().parent / "reports"
HEAD = REPORTS.parents[1] / "app/models/intent_head.json"
EXPECTED_N_EVAL = 400
DETECTOR_FLOORS = {
    "mirroring": {"recall": 0.85, "precision": 0.80},
    "velocity": {"recall": 0.90},
}
# Intentionally looser than FPR_LIMIT used for calibration.
HELD_OUT_FPR_CAP = 0.10


def read_report(name):
    return json.loads((REPORTS / f"{name}.json").read_text())


def main():
    failures = []
    reports = {name: read_report(name) for name in ("classifier", "majority", "mock", "detectors")}
    head_sha256 = sha256(HEAD.read_bytes()).hexdigest()
    head_mtime = HEAD.stat().st_mtime
    for name, report in reports.items():
        if report.get("head_sha256") != head_sha256:
            failures.append(f"{name} report does not match the current classifier head")
        if report.get("n_eval") != EXPECTED_N_EVAL:
            failures.append(f"{name} report must have n_eval={EXPECTED_N_EVAL}")
        generated = report.get("generated")
        if generated is None or datetime.fromisoformat(generated).timestamp() < head_mtime:
            failures.append(f"{name} report predates the classifier head or lacks a generation time")

    def minimum(metric, actual, floor):
        if not actual >= floor:
            failures.append(f"{metric} is {actual}, expected at least {floor}")

    classifier = reports["classifier"]["vs_claude"]["macro_f1"]
    minimum("Classifier macro-F1 vs Claude", classifier, 0.44)
    for name in ("majority", "mock"):
        baseline = reports[name]["vs_claude"]["macro_f1"]
        minimum(f"Classifier macro-F1 advantage over {name}", classifier - baseline, 0.25)

    detectors = reports["detectors"]["detectors"]
    for name in DETECTOR_FLOORS.keys() - detectors.keys():
        failures.append(f"{name} is missing from the detector report")
    for name, detector in detectors.items():
        metrics = detector["held_out"]["calibrated"]
        for metric, floor in DETECTOR_FLOORS.get(name, {}).items():
            minimum(f"{name} held-out {metric}", metrics[metric], floor)
        rates = metrics["fpr_by_family"]
        if not rates:
            failures.append(f"{name} has no held-out negative scenario rates")
        for family, rate in rates.items():
            if not rate <= HELD_OUT_FPR_CAP:
                failures.append(f"{name} held-out FPR for {family} is {rate}, expected at most {HELD_OUT_FPR_CAP}")

    if failures:
        print("Model quality gate failed:\n- " + "\n- ".join(failures), file=sys.stderr)
        return 1

    print("Model quality gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
