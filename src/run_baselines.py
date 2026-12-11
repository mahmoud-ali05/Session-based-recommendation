"""
Fit and evaluate the baselines, then save the results to results/results.json.

Usage (from the project root):
    python src/run_baselines.py
    python src/run_baselines.py --split val --max-samples 20000    # quick check
"""
import argparse
import pickle
import time
from pathlib import Path

from baselines import ItemKNN, Popularity, SessionPopularity
from evaluate import evaluate, print_table, save_result


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--max-samples", type=int, default=None, help="evaluate on the first N samples only")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--results", default="results/results.json")
    args = p.parse_args()

    d = Path(args.data)
    train_sessions = load(d / "train_sessions.pkl")
    prefixes, targets = load(d / f"{args.split}_samples.pkl")
    meta = load(d / "meta.pkl")
    num_items = meta["num_items"]

    if args.max_samples:
        prefixes, targets = prefixes[:args.max_samples], targets[:args.max_samples]
    print(f"Train sessions: {len(train_sessions):,} | evaluating on {len(targets):,} {args.split} samples")

    models = [
        (Popularity(), lambda m: m.fit(train_sessions)),
        (SessionPopularity(), lambda m: m.fit(train_sessions)),
        (ItemKNN(), lambda m: m.fit(train_sessions, num_items)),
    ]

    for model, fit in models:
        t0 = time.time()
        fit(model)
        train_s = time.time() - t0

        metrics = evaluate(model, prefixes, targets, num_items, k=args.k)
        metrics["train_s"] = train_s
        save_result(model.name, metrics, args.results)
        print(f"{model.name:<20} HR@{args.k}={metrics[f'HR@{args.k}']:.4f}  "
              f"MRR@{args.k}={metrics[f'MRR@{args.k}']:.4f}  ({train_s:.1f}s to fit)")

    print()
    print_table(args.results)


if __name__ == "__main__":
    main()
