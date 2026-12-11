"""
Extra analysis for the report:
  1. HR@10 / MRR@10 by prefix length (does context length help the GRU?)
  2. Paired bootstrap test: is GRU4Rec really better than the best classic methods?
  3. Charts: overall comparison bar chart + accuracy by prefix length

Usage (from the project root):
    python src/analysis.py --data data/processed_10pct --results results/results_10pct.json \
                           --gru models/gru4rec_10pct.pt --out results/analysis_10pct
PrefixSpan is skipped by default because fitting it is slow (add --with-prefixspan to include it).
"""
import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines import ItemKNN, Popularity, SessionPopularity
from seq_patterns import MarkovChain, PrefixSpanRec, SequentialRules


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def per_sample(model, prefixes, targets, k=10, batch_size=1024):
    """Return, for every test sample, whether it was a hit and its reciprocal rank."""
    n = len(targets)
    hit = np.zeros(n, dtype=bool)
    rr = np.zeros(n)

    def put(i, recs, target):
        recs = list(recs)
        if target in recs:
            hit[i] = True
            rr[i] = 1.0 / (recs.index(target) + 1)

    if hasattr(model, "recommend_batch"):
        for s in range(0, n, batch_size):
            batch = model.recommend_batch(prefixes[s:s + batch_size], k)
            for j, recs in enumerate(batch):
                put(s + j, recs, targets[s + j])
    else:
        for i, (p, t) in enumerate(zip(prefixes, targets)):
            put(i, model.recommend(p, k), t)
    return hit, rr


def bootstrap_diff(a, b, n_boot=1000, seed=0):
    """Paired bootstrap of mean(a) - mean(b). Returns (difference, ci_low, ci_high)."""
    rng = np.random.default_rng(seed)
    d = a.astype(float) - b.astype(float)
    n = len(d)
    means = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return d.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--results", default="results/results.json")
    p.add_argument("--gru", default="models/gru4rec.pt")
    p.add_argument("--out", default="results/analysis")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--with-prefixspan", action="store_true")
    p.add_argument("--ps-min-support", type=int, default=10)
    args = p.parse_args()

    d, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    k = args.k

    train_sessions = load(d / "train_sessions.pkl")
    prefixes, targets = load(d / "test_samples.pkl")
    num_items = load(d / "meta.pkl")["num_items"]
    print(f"{len(train_sessions):,} train sessions, {len(targets):,} test samples")

    # ---- fit / load the models (same settings as run_baselines / run_patterns) ----
    pop = Popularity().fit(train_sessions)
    models = {
        "Popularity": pop,
        "Session-Popularity": SessionPopularity().fit(train_sessions),
        "Item-KNN": ItemKNN().fit(train_sessions, num_items),
        "Markov chain": MarkovChain(pop).fit(train_sessions),
        "Sequential rules": SequentialRules(pop).fit(train_sessions),
    }
    if args.with_prefixspan:
        print("Fitting PrefixSpan (slow)...")
        models["PrefixSpan"] = PrefixSpanRec(pop, min_support=args.ps_min_support).fit(train_sessions)
    if Path(args.gru).exists():
        from gru4rec import GRU4RecRecommender          # imported here so torch is only needed for the GRU
        models["GRU4Rec"] = GRU4RecRecommender.load(args.gru)
    else:
        print(f"[note] {args.gru} not found, skipping GRU4Rec")

    # ---- per-sample hits ----
    scores = {}
    for name, model in models.items():
        print(f"Scoring {name}...")
        scores[name] = per_sample(model, prefixes, targets, k)

    # ---- 1. accuracy by prefix length ----
    lengths = np.array([len(x) for x in prefixes])
    edges = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 10 ** 9)]
    labels = ["1", "2", "3", "4-5", "6-10", "11+"]
    masks = [(lengths >= lo) & (lengths <= hi) for lo, hi in edges]

    print(f"\nHR@{k} by prefix length (number of clicks so far in the session)")
    print(f"{'Method':<20}" + "".join(f"{l:>9}" for l in labels))
    print(f"{'(samples)':<20}" + "".join(f"{int(m.sum()):>9,}" for m in masks))
    rows = {"HR": {}, "MRR": {}}
    for name, (hit, rr) in scores.items():
        rows["HR"][name] = [hit[m].mean() if m.any() else np.nan for m in masks]
        rows["MRR"][name] = [rr[m].mean() if m.any() else np.nan for m in masks]
        print(f"{name:<20}" + "".join(f"{v:>9.4f}" for v in rows["HR"][name]))

    with open(out / "by_length.csv", "w") as f:
        f.write("metric,method," + ",".join(labels) + "\n")
        f.write("samples,all," + ",".join(str(int(m.sum())) for m in masks) + "\n")
        for metric in ("HR", "MRR"):
            for name, vals in rows[metric].items():
                f.write(f"{metric}@{k},{name}," + ",".join(f"{v:.4f}" for v in vals) + "\n")

    # ---- 2. significance test ----
    if "GRU4Rec" in scores:
        print("\nPaired bootstrap, GRU4Rec minus other method (95% CI, 1000 resamples)")
        for other in ("Sequential rules", "Markov chain"):
            for idx, metric in ((0, f"HR@{k}"), (1, f"MRR@{k}")):
                diff, lo, hi = bootstrap_diff(scores["GRU4Rec"][idx], scores[other][idx])
                verdict = "significant" if (lo > 0 or hi < 0) else "NOT significant"
                print(f"  vs {other:<17} {metric:<7} diff {diff:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  -> {verdict}")

    # ---- 3. charts ----
    plt.figure(figsize=(8, 5))
    for name, vals in rows["HR"].items():
        plt.plot(labels, vals, marker="o", label=name)
    plt.xlabel("Clicks so far in the session (prefix length)")
    plt.ylabel(f"HR@{k}")
    plt.title(f"Accuracy by prefix length")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "hr_by_length.png", dpi=150)
    plt.close()

    results_path = Path(args.results)
    if results_path.exists():
        res = json.loads(results_path.read_text())
        names = sorted(res, key=lambda n: res[n].get(f"HR@{k}", 0))
        y = np.arange(len(names))
        plt.figure(figsize=(8, 5))
        plt.barh(y + 0.2, [res[n][f"HR@{k}"] for n in names], height=0.4, label=f"HR@{k}")
        plt.barh(y - 0.2, [res[n][f"MRR@{k}"] for n in names], height=0.4, label=f"MRR@{k}")
        plt.yticks(y, names)
        plt.xlabel("score")
        plt.title("Method comparison on the test set")
        plt.legend()
        plt.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(out / "comparison.png", dpi=150)
        plt.close()

    print(f"\nSaved to {out.resolve()}: by_length.csv, hr_by_length.png, comparison.png")


if __name__ == "__main__":
    main()
