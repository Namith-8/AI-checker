"""calibrate.py - measure the detectors on labelled 2026 data and fit the ensemble.

    python calibrate.py                 # score (cached), evaluate, fit, print constants
    python calibrate.py --baseline      # also score the old Hello-SimpleAI model

Data (downloaded via the Hugging Face datasets-server API, ~2,000 samples):
  * coai/ai-text-detection-benchmark  - human arXiv abstracts + paraphrases of
    them by Claude Opus 4.5, Claude Sonnet 4.5, GPT-5.2 and Gemini 3 Pro.
  * textsightai/ai-text-detection-benchmark-2026 - human Wikipedia (pre-2022),
    public-domain literature and PubMed papers by non-native English authors,
    plus 2026 AI text (Claude Opus 5, Claude Haiku 4.5, GPT-4.1, gpt-oss, Qwen).

Paste the printed constants into ai_check.py.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CACHE = HERE / "calibration"
DATA = CACHE / "benchmark.json"


def _get(url: str):
    for attempt in range(4):
        try:
            return json.load(urllib.request.urlopen(url, timeout=60))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3)


def _rows(ds: str, cfg: str, split: str, n: int) -> list[dict]:
    rows = []
    for off in range(0, n, 100):
        r = _get(f"https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}&split={split}"
                 f"&offset={off}&length=100")
        rows += [x["row"] for x in r["rows"]]
    return rows


def load_benchmark() -> list[dict]:
    if DATA.exists():
        return json.loads(DATA.read_text(encoding="utf-8"))
    CACHE.mkdir(exist_ok=True)
    out = []
    for r in _rows("coai/ai-text-detection-benchmark", "default", "test", 1190):
        out.append(dict(ds="coai", label=int(r["label_text"] == "ai"), src=r["model_name"], text=r["text"]))
    ts = "textsightai/ai-text-detection-benchmark-2026"
    for cfg, n in [("ai_generated_2026", 56), ("human_literature_publicdomain", 306),
                   ("human_pmc_ccby_nonanglophone", 183), ("human_wikipedia_pre2022", 155)]:
        for r in _rows(ts, cfg, "train", n):
            out.append(dict(ds="textsight", label=int(r["label"] == "ai"), src=r.get("source") or cfg, text=r["text"]))
    DATA.write_text(json.dumps(out), encoding="utf-8")
    return out


def cached_scores(name: str, texts: list[str], fn) -> np.ndarray:
    f = CACHE / f"scores_{name}.npy"
    if f.exists():
        return np.load(f)
    t0 = time.perf_counter()
    vals = []
    for s in range(0, len(texts), 32):
        vals += fn(texts[s:s + 32])
        print(f"  {name}: {len(vals)}/{len(texts)}  ({time.perf_counter() - t0:.0f}s)", end="\r", flush=True)
    print()
    arr = np.array(vals, dtype=np.float64)
    np.save(f, arr)
    return arr


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def tpr_at_fpr(y, s, fpr):
    thr = np.quantile(s[y == 0], 1 - fpr)
    return float((s[y == 1] > thr).mean()), float(thr)


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 200) -> np.ndarray:
    """Newton's method logistic regression with intercept. Returns [b0, b1, ...]."""
    Xb = np.hstack([np.ones((len(X), 1)), X])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def report(name: str, y, s, groups):
    a = auroc(y, s)
    t1, _ = tpr_at_fpr(y, s, 0.01)
    t5, _ = tpr_at_fpr(y, s, 0.05)
    print(f"{name:<28} AUROC {a:.3f}   TPR@1%FPR {t1:5.1%}   TPR@5%FPR {t5:5.1%}")


def per_group(y, p, groups, thr):
    by = defaultdict(list)
    for yi, pi, g in zip(y, p, groups):
        by[g].append((yi, pi))
    for g, v in sorted(by.items()):
        yy = np.array([a for a, _ in v])
        pp = np.array([b for _, b in v])
        if yy[0] == 1:
            print(f"    {g:<34} n={len(v):4d}  detected (TPR)      {np.mean(pp >= thr):6.1%}")
        else:
            print(f"    {g:<34} n={len(v):4d}  falsely flagged (FPR) {np.mean(pp >= thr):6.1%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true")
    args = ap.parse_args()

    import ai_check

    data = load_benchmark()
    texts = [d["text"] for d in data]
    y = np.array([d["label"] for d in data], dtype=float)
    groups = [f"{'AI' if d['label'] else 'human'}: {d['src']}" for d in data]
    print(f"{len(data)} samples: {int(y.sum())} AI, {int((1 - y).sum())} human")

    clf = ai_check.DesklibClassifier()
    s_clf = cached_scores("classifier", texts, clf.logits)
    del clf
    bino = ai_check.Binoculars()
    s_bino = cached_scores("binoculars", texts, bino.scores)
    del bino

    if args.baseline:
        import torch
        from transformers import pipeline

        pipe = pipeline("text-classification", model="Hello-SimpleAI/chatgpt-detector-roberta", device=-1)

        def old(batch):
            res = pipe(batch, truncation=True, max_length=512, top_k=None)
            return [next(x["score"] for x in r if x["label"].lower() == "chatgpt") for r in res]

        s_old = cached_scores("baseline_hello_simpleai", texts, old)
        report("OLD: Hello-SimpleAI", y, s_old, groups)
        per_group(y, s_old, groups, 0.5)

    print()
    report("desklib academic (logit)", y, s_clf, groups)
    report("Binoculars (-score)", y, -s_bino, groups)

    # Cross-validated ensemble (5 folds) so reported numbers are out-of-sample.
    X = np.c_[s_clf, s_bino]
    rng = np.random.default_rng(0)
    folds = rng.integers(0, 5, len(y))
    oof = np.zeros(len(y))
    for k in range(5):
        tr, te = folds != k, folds == k
        w = fit_logistic(X[tr], y[tr])
        oof[te] = 1 / (1 + np.exp(-(w[0] + X[te] @ w[1:])))
    report("ENSEMBLE (5-fold CV)", y, oof, groups)

    constants = []
    for label, cols, names in [("ENSEMBLE", [0, 1], ("ENSEMBLE_B0", "ENSEMBLE_B_CLF", "ENSEMBLE_B_BINO"),),
                               ("CLASSIFIER ONLY", [0], ("CLF_ONLY_B0", "CLF_ONLY_B_CLF"))]:
        Xm = X[:, cols]
        oof = np.zeros(len(y))
        for k in range(5):
            tr, te = folds != k, folds == k
            wk = fit_logistic(Xm[tr], y[tr])
            oof[te] = 1 / (1 + np.exp(-(wk[0] + Xm[te] @ wk[1:])))
        w = fit_logistic(Xm, y)
        # Threshold: the out-of-sample 99th percentile of human scores (=> ~1% FPR per window).
        thr = math.ceil(float(max(0.5, np.quantile(oof[y == 0], 0.99))) * 100) / 100
        print(f"\n== {label}: per-group results at threshold {thr:.2f} (out-of-sample) ==")
        per_group(y, oof, groups, thr)
        print(f"  Overall: FPR {np.mean(oof[y == 0] >= thr):.1%}  TPR {np.mean(oof[y == 1] >= thr):.1%}")
        constants += [f"{n} = {v:.4f}" for n, v in zip(names, w)]
        constants.append(f"{'SENTENCE_THRESHOLD' if label == 'ENSEMBLE' else 'CLF_ONLY_THRESHOLD'} = {thr:.2f}")
    print("\nPaste into ai_check.py:\n" + "\n".join(constants))


if __name__ == "__main__":
    main()
