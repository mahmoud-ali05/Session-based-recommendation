"""
Train GRU4Rec, evaluate it on the test set, save the model and add the result
to results/results.json.

Usage (from the project root):
    python src/run_gru.py --epochs 1 --train-sessions 20000 --max-samples 20000 --no-save   # smoke test
    python src/run_gru.py                                                                    # full run
    python src/run_gru.py --hidden 512 --emb 200 --epochs 30                                 # bigger model
"""
import argparse
import pickle
import time
from pathlib import Path

from evaluate import evaluate, print_table, save_result
from gru4rec import GRU4RecRecommender


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--max-samples", type=int, default=None, help="evaluate on the first N samples only")
    p.add_argument("--train-sessions", type=int, default=None, help="train on the N most recent sessions only")
    p.add_argument("--val-samples", type=int, default=20000, help="validation samples used for early stopping")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--emb", type=int, default=128)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--max-len", type=int, default=50)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--save", default="models/gru4rec.pt")
    p.add_argument("--no-save", action="store_true", help="do not save the model or the results")
    p.add_argument("--results", default="results/results.json")
    args = p.parse_args()

    d = Path(args.data)
    train_sessions = load(d / "train_sessions.pkl")
    val_prefixes, val_targets = load(d / "val_samples.pkl")
    prefixes, targets = load(d / f"{args.split}_samples.pkl")
    num_items = load(d / "meta.pkl")["num_items"]

    if args.train_sessions:
        train_sessions = train_sessions[-args.train_sessions:]
    if args.max_samples:
        prefixes, targets = prefixes[:args.max_samples], targets[:args.max_samples]

    # evenly spaced validation subset (the file is ordered by time, so don't just take the first N)
    step = max(1, len(val_targets) // args.val_samples)
    val_prefixes, val_targets = val_prefixes[::step], val_targets[::step]
    print(f"Train sessions: {len(train_sessions):,} | validation samples: {len(val_targets):,} "
          f"| evaluating on {len(targets):,} {args.split} samples")

    model = GRU4RecRecommender(
        num_items, emb_dim=args.emb, hidden_dim=args.hidden, num_layers=args.layers,
        dropout=args.dropout, lr=args.lr, batch_size=args.batch, epochs=args.epochs,
        patience=args.patience, max_len=args.max_len, device=args.device)

    t0 = time.time()
    model.fit(train_sessions, val_prefixes, val_targets)
    train_s = time.time() - t0

    metrics = evaluate(model, prefixes, targets, num_items, k=args.k)
    metrics["train_s"] = train_s
    metrics["epochs_run"] = len(model.history)
    print(f"\nGRU4Rec  HR@{args.k}={metrics[f'HR@{args.k}']:.4f}  MRR@{args.k}={metrics[f'MRR@{args.k}']:.4f}  "
          f"(trained {train_s:.0f}s on {model.device})")

    if not args.no_save:
        model.save(args.save)
        save_result("GRU4Rec", metrics, args.results)
        print(f"Model saved to {args.save}\n")
        print_table(args.results)


if __name__ == "__main__":
    main()
