"""
Shared evaluation code. Every method (baselines, Markov chain, rules, GRU4Rec)
is scored with the SAME function on the SAME test samples, so the comparison is fair.

A model only needs ONE of these methods:
    model.recommend(prefix, k)          -> list of k item indices (best first)
    model.recommend_batch(prefixes, k)  -> list of lists (faster, used by the GRU)
"""
import json
import time
from pathlib import Path


def evaluate(model, prefixes, targets, num_items, k=10, batch_size=1024):
    """
    Metrics over all (prefix -> next item) samples:
      HR@k       : share of samples where the true next item is in the top k
      MRR@k      : mean of 1/rank of the true item (0 if it is not in the top k)
      coverage   : share of the catalog that was ever recommended
      infer_ms   : average inference time per sample in milliseconds
    num_items is the value from meta.pkl (it includes padding index 0).
    """
    n = len(targets)
    hits, rr = 0, 0.0
    recommended = set()

    def score(recs, target):
        nonlocal hits, rr
        recommended.update(recs)
        if target in recs:
            hits += 1
            rr += 1.0 / (recs.index(target) + 1)

    start = time.time()
    if hasattr(model, "recommend_batch"):
        for i in range(0, n, batch_size):
            batch = model.recommend_batch(prefixes[i:i + batch_size], k)
            for recs, target in zip(batch, targets[i:i + batch_size]):
                score(list(recs), target)
    else:
        for prefix, target in zip(prefixes, targets):
            score(list(model.recommend(prefix, k)), target)
    elapsed = time.time() - start

    return {
        f"HR@{k}": hits / n,
        f"MRR@{k}": rr / n,
        "coverage": len(recommended) / (num_items - 1),  # minus the padding index
        "infer_ms": 1000 * elapsed / n,
        "n_samples": n,
    }


def save_result(name, metrics, path="results/results.json"):
    """Add or update one method's row in the shared results file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = {**data.get(name, {}), **metrics}
    path.write_text(json.dumps(data, indent=2))


def print_table(path="results/results.json"):
    data = json.loads(Path(path).read_text())
    cols = ["HR@10", "MRR@10", "coverage", "train_s", "infer_ms"]
    print(f"{'Method':<22}" + "".join(f"{c:>11}" for c in cols))
    for name, m in data.items():
        row = "".join(f"{m[c]:>11.4f}" if c in m else f"{'-':>11}" for c in cols)
        print(f"{name:<22}{row}")
