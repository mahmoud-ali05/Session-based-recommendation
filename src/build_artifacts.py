"""
Fit the fast models once and save everything the Streamlit app needs to artifacts/,
so the app starts instantly and never retrains anything.

The GRU4Rec weights are NOT copied: the app loads them from the .pt file that run_gru.py saved.

Usage (from the project root):
    python src/build_artifacts.py
    python src/build_artifacts.py --data data/processed --results results/results.json \
           --gru models/gru4rec.pt --analysis results/analysis          # for the 3% experiment
    python src/build_artifacts.py --with-prefixspan                     # adds PrefixSpan (slow, ~20 min)
"""
import argparse
import json
import pickle
import random
from collections import Counter
from pathlib import Path

import numpy as np

from baselines import ItemKNN, Popularity, SessionPopularity
from seq_patterns import MarkovChain, PrefixSpanRec, SequentialRules


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def dump(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed_10pct")
    p.add_argument("--results", default="results/results_10pct.json")
    p.add_argument("--gru", default="models/gru4rec_10pct.pt")
    p.add_argument("--analysis", default="results/analysis_10pct")
    p.add_argument("--out", default="artifacts")
    p.add_argument("--n-demo", type=int, default=300, help="number of demo test sessions for the app")
    p.add_argument("--with-prefixspan", action="store_true")
    p.add_argument("--ps-min-support", type=int, default=10)
    args = p.parse_args()

    d, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_sessions = load(d / "train_sessions.pkl")
    test_sessions = load(d / "test_sessions.pkl")
    item2idx = {int(k): int(v) for k, v in load(d / "item2idx.pkl").items()}   # plain Python ints
    num_items = load(d / "meta.pkl")["num_items"]
    print(f"{len(train_sessions):,} train sessions, {num_items - 1:,} items")

    # ---- fit the fast models (same settings as the evaluation scripts) ----
    print("Fitting models...")
    pop = Popularity().fit(train_sessions)
    knn = ItemKNN().fit(train_sessions, num_items)
    knn.sim = knn.sim.astype(np.float32)          # half the file size, same rankings
    models = {
        "Popularity": pop,
        "Session-Popularity": SessionPopularity().fit(train_sessions),
        "Item-KNN": knn,
        "Markov chain": MarkovChain(pop).fit(train_sessions),
        "Sequential rules": SequentialRules(pop).fit(train_sessions),
    }
    if args.with_prefixspan:
        print("Fitting PrefixSpan (slow)...")
        models["PrefixSpan"] = PrefixSpanRec(pop, min_support=args.ps_min_support).fit(train_sessions)

    # ---- item info for displaying original item ids ----
    idx2item = {i: item for item, i in item2idx.items()}
    clicks = Counter(i for s in train_sessions for i in s)
    item_info = {
        "item2idx": item2idx,
        "idx2item": idx2item,
        "item_clicks": dict(clicks),
        "popular_ids": [idx2item[i] for i, _ in clicks.most_common(20)],
    }

    # ---- demo sessions: random test sessions of moderate length ----
    rng = random.Random(0)
    candidates = [s for s in test_sessions if 3 <= len(s) <= 15]
    demo = rng.sample(candidates, min(args.n_demo, len(candidates)))

    # ---- save ----
    dump(models, out / "models.pkl")
    dump(item_info, out / "item_info.pkl")
    dump(demo, out / "demo_sessions.pkl")
    (out / "config.json").write_text(json.dumps({
        "results": args.results,
        "gru": args.gru,
        "analysis": args.analysis,
        "num_items": num_items,
    }, indent=2))

    # ---- sanity check: reload and recommend ----
    reloaded = load(out / "models.pkl")
    prefix = demo[0][:2]
    for name, m in reloaded.items():
        top3 = [idx2item[i] for i, _ in m.recommend_scored(prefix, 3)]
        print(f"  {name:<20} reloaded OK, top-3 for a demo session: {top3}")

    size_mb = sum(f.stat().st_size for f in out.glob("*.pkl")) / 1e6
    print(f"\nSaved to {out.resolve()} ({size_mb:.0f} MB). Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
