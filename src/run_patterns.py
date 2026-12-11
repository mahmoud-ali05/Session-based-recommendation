"""
Fit and evaluate the sequential-pattern methods (Markov chain, sequential rules,
PrefixSpan) and add them to results/results.json.

Usage (from the project root):
    python src/run_patterns.py --split val --max-samples 20000     # quick check
    python src/run_patterns.py                                     # full test set
    python src/run_patterns.py --fallback knn                      # fill gaps with Item-KNN

--fallback decides what fills the list when a method finds fewer than 10 items:
    popularity (default, keeps the comparison "pure"), session_pop, knn
"""
import argparse
import pickle
import time
from pathlib import Path

from baselines import ItemKNN, Popularity, SessionPopularity
from evaluate import evaluate, print_table, save_result
from seq_patterns import MarkovChain, PrefixSpanRec, SequentialRules


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--results", default="results/results.json")
    p.add_argument("--fallback", choices=["popularity", "session_pop", "knn"], default="popularity")
    p.add_argument("--window", type=int, default=10, help="sequential rules: window size")
    p.add_argument("--rule-min-support", type=int, default=2, help="sequential rules: min occurrences")
    p.add_argument("--ps-min-support", type=int, default=10, help="PrefixSpan: min sessions per pattern")
    p.add_argument("--ps-max-len", type=int, default=3, help="PrefixSpan: longest pattern")
    p.add_argument("--ps-sessions", type=int, default=None, help="PrefixSpan: use only the N most recent train sessions")
    args = p.parse_args()

    d = Path(args.data)
    train_sessions = load(d / "train_sessions.pkl")
    prefixes, targets = load(d / f"{args.split}_samples.pkl")
    num_items = load(d / "meta.pkl")["num_items"]
    if args.max_samples:
        prefixes, targets = prefixes[:args.max_samples], targets[:args.max_samples]
    print(f"Train sessions: {len(train_sessions):,} | evaluating on {len(targets):,} {args.split} samples")

    # fallback model, used only to fill lists when a method finds < k items
    if args.fallback == "knn":
        fallback = ItemKNN().fit(train_sessions, num_items)
    elif args.fallback == "session_pop":
        fallback = SessionPopularity().fit(train_sessions)
    else:
        fallback = Popularity().fit(train_sessions)
    suffix = "" if args.fallback == "popularity" else f" (+{args.fallback})"

    models = [
        MarkovChain(fallback),
        SequentialRules(fallback, window=args.window, min_support=args.rule_min_support),
        PrefixSpanRec(fallback, min_support=args.ps_min_support, max_len=args.ps_max_len,
                      max_sessions=args.ps_sessions),
    ]

    for model in models:
        print(f"\nFitting {model.name}...")
        t0 = time.time()
        model.fit(train_sessions)
        train_s = time.time() - t0
        if hasattr(model, "n_rules"):
            print(f"  mined {len(model.patterns):,} patterns -> {model.n_rules:,} rules")

        metrics = evaluate(model, prefixes, targets, num_items, k=args.k)
        metrics["train_s"] = train_s
        metrics["fallback_rate"] = model.fallback_rate()
        save_result(model.name + suffix, metrics, args.results)
        print(f"  HR@{args.k}={metrics[f'HR@{args.k}']:.4f}  MRR@{args.k}={metrics[f'MRR@{args.k}']:.4f}  "
              f"fit {train_s:.1f}s  needed fallback in {metrics['fallback_rate']:.1%} of lists")

    print()
    print_table(args.results)


if __name__ == "__main__":
    main()
