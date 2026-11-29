"""One-shot zero-shot check of a local MLX LLM as an intent classifier (rubric prompt fixed in advance,
no tuning on the eval set). Reads next-token probabilities for the six label words.
usage: eval_llm.py <local mlx model dir>"""
import json
import pathlib
import sys
import time

import mlx.core as mx
from mlx_lm import load

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from evaluate import build_report, load_eval

from app.services.intent_classifier import INTENT_LABELS

path = sys.argv[1]
model, tok = load(path)
rubric = (pathlib.Path(__file__).parent / "data" / "RUBRIC.md").read_text()
first = [tok.encode(label)[0] for label in INTENT_LABELS]
assert len(set(first)) == len(INTENT_LABELS), "label first tokens collide"

def probs(text):
    msgs = [{"role": "system", "content": rubric + "\nAnswer with exactly one label word and nothing else."},
            {"role": "user", "content": f"Message: {text}\nLabel:"}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    logits = model(mx.array(tok.encode(prompt))[None])[0, -1][mx.array(first)]
    return mx.softmax(logits.astype(mx.float32)).tolist()

ids, texts, gpt, claude = load_eval()
t0 = time.time()
P = {}
for n, i in enumerate(ids, 1):
    P[i] = probs(texts[i])
    if n % 25 == 0:
        print(f"{n}/{len(ids)} {(time.time() - t0) / n * 1000:.0f} ms/msg", flush=True)
ms = (time.time() - t0) / len(ids) * 1000
pred = {i: INTENT_LABELS[max(range(len(INTENT_LABELS)), key=P[i].__getitem__)] for i in ids}
rep = build_report(ids, texts, gpt, claude, pred, predictor="llm_zeroshot",
                   model=pathlib.Path(path).name, ms_per_message=round(ms, 1))
pathlib.Path(__file__).with_name("reports").joinpath("llm_zeroshot.json").write_text(json.dumps(rep, indent=1))
print(f"llm_zeroshot ({rep['model']}) {ms:.0f} ms/msg")
for k in ("vs_claude", "vs_gpt", "vs_agreed"):
    print(f"  {k:10s} n={rep[k]['n']} acc={rep[k]['accuracy']} macroF1={rep[k]['macro_f1']} per-class={rep[k]['per_class_f1']}")
