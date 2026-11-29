"""Score an intent predictor against two independent annotators.
usage: evaluate.py <predictor: mock|classifier> [--gate-margin 0.05]
Reports annotator agreement (Cohen's kappa), then accuracy / macro-F1 against each annotator
and against the subset where both agree. Writes reports/<predictor>.json."""
import argparse
import json
import pathlib
import sys
from datetime import datetime, timezone
from hashlib import sha256

from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE.parent))
from app.services.intent_classifier import INTENT_LABELS as LABELS  # noqa: E402
from app.services.intent_classifier import IntentClassifier  # noqa: E402


def load(path):
    return {r["id"]: r["label"] for r in map(json.loads, open(path))}


def load_eval():
    texts = {r["id"]: r["text"] for r in map(json.loads, open(DATA / "eval_unlabeled.jsonl"))}
    gpt = load(DATA / "eval_gpt.jsonl")
    claude = {}
    for part in "abcd":
        claude.update(load(DATA / f"eval_claude_{part}.jsonl"))
    ids = [i for i in texts if i in gpt and i in claude]
    return ids, texts, gpt, claude


def predict_mock(texts):
    from app.services.chromatic_encoder import ChromaticEncoder
    enc = ChromaticEncoder(mode="mock")
    now = datetime.now(timezone.utc)
    return [enc.encode("eval", "u", t, now, 0.75).intent_label for t in texts]


def predict_classifier(texts):
    clf = IntentClassifier.load()
    return clf.predict_labels(texts)


def predict_majority(texts):
    return ["other"] * len(texts)  # trivial floor: always the most common label


PREDICTORS = {"mock": predict_mock, "classifier": predict_classifier, "majority": predict_majority}


def score(pred, gold):
    return {"n": len(gold), "accuracy": round(accuracy_score(gold, pred), 4),
            "macro_f1": round(f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0), 4),
            "per_class_f1": dict(zip(LABELS, map(lambda x: round(float(x), 3),
                                                  f1_score(gold, pred, labels=LABELS, average=None, zero_division=0)))),
            "confusion": confusion_matrix(gold, pred, labels=LABELS).tolist()}


def build_report(ids, texts, second, claude, pred, **extra):
    g, c = [second[i] for i in ids], [claude[i] for i in ids]
    agreed = [i for i in ids if second[i] == claude[i]]
    return {
        **extra,
        "n_eval": len(ids),
        "vs_gpt": score([pred[i] for i in ids], g),
        "vs_claude": score([pred[i] for i in ids], c),
        "vs_agreed": score([pred[i] for i in agreed], [second[i] for i in agreed]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictor", choices=PREDICTORS)
    args = ap.parse_args()
    head_sha256 = sha256((HERE.parent / "app/models/intent_head.json").read_bytes()).hexdigest()
    ids, texts, gpt, claude = load_eval()
    pred = dict(zip(ids, PREDICTORS[args.predictor]([texts[i] for i in ids]), strict=True))
    report = build_report(ids, texts, gpt, claude, pred, predictor=args.predictor,
                          head_sha256=head_sha256, generated=datetime.now(timezone.utc).isoformat())
    report.update(
        labels=LABELS,
        annotator_kappa=round(cohen_kappa_score([gpt[i] for i in ids], [claude[i] for i in ids],
                                               labels=LABELS), 4),
        annotator_raw_agreement=round(report["vs_agreed"]["n"] / len(ids), 4),
    )
    (HERE / "reports").mkdir(exist_ok=True)
    (HERE / "reports" / f"{args.predictor}.json").write_text(json.dumps(report, indent=1))
    print(f"{args.predictor}: kappa(annotators)={report['annotator_kappa']} agree={report['annotator_raw_agreement']}")
    for k in ("vs_claude", "vs_gpt", "vs_agreed"):
        print(f"  {k:10s} n={report[k]['n']:3d} acc={report[k]['accuracy']} macroF1={report[k]['macro_f1']}")


if __name__ == "__main__":
    main()
