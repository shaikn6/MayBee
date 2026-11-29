# Model card: maybee intent classifier

## What it does
Maps one English message to a probability over six labels: `curiosity`, `empathy`, `vulnerability`,
`deflection`, `dominance`, `other`. The label sets the hue of the message's OKLCH colour; `other`
lowers its chroma. `mirroring` is **not** classified from text: it is a relation between two
turns and comes from style convergence with the previous partner turn (see CONTRACT.md).

## Architecture
Two ONNX sentence-embedding models on CPU (`BAAI/bge-base-en-v1.5` + `BAAI/bge-small-en-v1.5`,
concatenated), a multinomial logistic-regression head (balanced class weights, C=3) and an
abstention threshold (0.35) chosen by 5-fold cross-validation on the training rows only.
Word-level highlighting is batched occlusion against the same classifier. About 77 ms per message
on an M2 Pro. It runs unchanged in Docker and CI (no Metal, no GPU).

The optional MLX layer (native macOS only) is used exclusively to write plain-language subtext
and suggested replies. The held-out table includes the earlier Qwen classification benchmark.

## Data and labels
- Text: 3,600 training and 400 held-out Reddit comments sampled with a fixed seed from the public
  GoEmotions dataset (Apache-2.0). The text is not committed; `ml/sample_data.py` regenerates it.
  Labels are committed (`ml/data/*.jsonl`, ids and labels only).
- Rubric: `ml/data/RUBRIC.md`, applied identically by every annotator.
- Training labels: GPT (via Codex), annotated by reading each message. Held-out labels: Claude
  (primary) and GPT (second annotator). The training annotator is not the primary test annotator,
  so the headline score is not graded by the model family that produced the training labels.
- Annotator agreement on the held-out set: Cohen's kappa **0.59**, raw agreement **70%**. This is
  the practical ceiling: no model can be expected to agree with a labeler more than the labelers
  agree with each other.
- Selection (model, C, class weights, abstention) used cross-validation on training rows only.
  The held-out set was scored three times in total: for the first trained head (macro-F1 0.40), for the
  head chosen by cross-validation (0.47, the shipped one) and for the zero-shot LLM comparison (0.39). No
  setting was chosen by looking at those scores; the 0.47 head was picked by cross-validation before it was scored.

## Held-out results (400 messages, labels = Claude)
| Predictor | Accuracy | Macro-F1 |
|---|---|---|
| Previous word-list mock | 0.06 | 0.04 |
| Always `other` (majority) | 0.58 | 0.12 |
| Zero-shot Qwen3-4B (MLX, rubric prompt) | 0.34 | 0.39 |
| **Shipped classifier** | **0.52** | **0.47** |

On the 280 messages where both annotators agree: accuracy 0.62, macro-F1 0.53. Against the second
annotator (GPT): accuracy 0.57, macro-F1 0.53.

Per-class F1 (vs Claude): empathy 0.72, curiosity 0.58, other 0.53, dominance 0.51,
vulnerability 0.33, deflection 0.13.

## Known limits (read before trusting a colour)
- Training texts were 20–280 characters. Serving accepts up to 2,000 characters, so messages shorter than 20 or longer than 280 characters fall outside the training range.
- **Always-`other` has higher accuracy than the classifier.** The classifier trades accuracy for
  finding the rarer intents; use macro-F1, not accuracy, to judge it. Plain neutral sentences are
  the largest error: about 60% of messages the annotators call `other` receive an intent label.
- **Deflection and vulnerability are weak.** The held-out set has roughly 15 deflection and 13
  vulnerability examples, so those two numbers are noisy (several points either way) and low.
- **Small evaluation.** 400 messages gives roughly ±5 points on accuracy and wider on per-class F1.
- **Labels come from LLM annotators, not people**, and the rubric is ours. Agreement of 0.59 kappa
  shows the task is subjective.
- **Domain shift.** Trained and tested on public Reddit comments, not private one-to-one chats.
  Performance on real dating or friendship conversations is unmeasured.
- **English only. Sarcasm, irony, slang and code-switching are not handled.**
- Occlusion highlights show what moved the classifier, not why a person wrote something.

## Intended use
Advisory display for the person who is chatting (a "second reader"). It is **not** for ranking,
screening, banning or making any decision about a person without a human reviewing it.
The safety detectors built on top of it (mirroring, velocity) are described in
`backend/ml/reports/detectors.md` with their measured false-positive rates.

## Reproduce
```bash
cd backend
.venv/bin/python ml/sample_data.py ml/data   # regenerate text from the fixed seed
.venv/bin/python ml/train.py                 # retrain from committed labels
.venv/bin/python ml/evaluate.py classifier   # held-out score (run once, do not tune on it)
```
