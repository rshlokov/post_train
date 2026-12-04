import re
from collections import Counter
from math import comb

import numpy as np

from vllm_utils import generate

NUMBER_RE = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def extract_answer(text):
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            break
    else:
        return None
    s = text[i:j]
    for token in ["\\$", "$", "\\%", "%", ",", "{", "}"]:
        s = s.replace(token, "")
    s = re.sub(r"\s+", "", s).rstrip(".")
    if NUMBER_RE.fullmatch(s):
        return float(s)
    else:
        return None


def is_correct(pred, gold):
    return pred is not None and abs(pred - float(gold)) < 1e-4


def format_ok(text, finish_reason):
    return (finish_reason == "stop" and text.count("\\boxed{") == 1 and extract_answer(text) is not None)


def is_repetitive(text):
    words = text.split()
    counts = Counter(tuple(words[i:i + 10]) for i in range(len(words) - 10 + 1))
    return any(c >= 3 for c in counts.values())


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1 - comb(n - c, k) / comb(n, k)


def evaluate(llm, problems, prefix="", stop=None, lora_path=None, lora_id=None, n_samples=4):

    prompts = [prefix + q for q in problems["question"]]
    golds = problems["answer"]
    kw = dict(max_tokens=512, stop=stop, lora_path=lora_path, lora_id=lora_id)

    greedy = [out[0] for out in generate(llm, prompts, temperature=0.0, **kw)]
    correct = [is_correct(extract_answer(g["text"]), gold) for g, gold in zip(greedy, golds)]
    p = np.mean(correct)
    ci = 1.96 * np.sqrt(p * (1 - p) / len(correct))

    sampled = generate(llm, prompts, n=n_samples, temperature=0.6, top_p=0.95, **kw)
    pass1 = np.mean([
        pass_at_k(n_samples, sum(is_correct(extract_answer(s["text"]), gold) for s in samples), 1)
        for samples, gold in zip(sampled, golds)
    ])

    return {
        "greedy_acc": float(p),
        "greedy_ci": float(ci),
        f"pass@1 (n={n_samples})": float(pass1),
        "format_ok": float(np.mean([format_ok(g["text"], g["finish_reason"]) for g in greedy])),
        "repetition_rate": float(np.mean([is_repetitive(g["text"]) for g in greedy])),
        "truncation_rate": float(np.mean([g["finish_reason"] == "length" for g in greedy])),
        "mean_length": float(np.mean([len(g["token_ids"]) for g in greedy])),
    }
