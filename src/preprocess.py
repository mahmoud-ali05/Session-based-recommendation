"""
Step 3 - Preprocessing for session-based next-item recommendation.

Usage (from the project root):
    python src/preprocess.py --dataset yoochoose
    python src/preprocess.py --dataset diginetica --test-days 7 --val-days 7

Outputs (in data/processed/):
    train_sessions.pkl / val_sessions.pkl / test_sessions.pkl   -> list of sessions (lists of item indices)
    train_samples.pkl  / val_samples.pkl  / test_samples.pkl    -> (prefixes, targets)
    item2idx.pkl                                                -> {original_item_id: index}
    meta.pkl                                                    -> num_items, stats
Item indices start at 1. Index 0 is reserved for padding (used by the GRU model).
"""
import argparse
import pickle
from pathlib import Path

import pandas as pd

EPOCH = pd.Timestamp("1970-01-01")


# ----------------------------------------------------------------------------
# 1. Loading
# ----------------------------------------------------------------------------
def load_yoochoose(path):
    """yoochoose-clicks.dat has no header: session_id, timestamp, item_id, category."""
    chunks = []
    reader = pd.read_csv(
        path,
        header=None,
        names=["session_id", "timestamp", "item_id", "category"],
        usecols=[0, 1, 2],
        dtype={"session_id": "int32", "item_id": "int32"},
        chunksize=2_000_000,
    )
    for chunk in reader:
        ts = pd.to_datetime(chunk["timestamp"], utc=True).dt.tz_localize(None)
        chunk["timestamp"] = (ts - EPOCH).dt.total_seconds()  # seconds since 1970
        chunks.append(chunk)
        print(f"  loaded {sum(len(c) for c in chunks):,} rows", end="\r")
    print()
    return pd.concat(chunks, ignore_index=True)


def load_diginetica(path):
    """train-item-views.csv: sessionId;userId;itemId;timeframe;eventdate (';' separated)."""
    df = pd.read_csv(path, sep=";", usecols=["sessionId", "itemId", "timeframe", "eventdate"])
    day = (pd.to_datetime(df["eventdate"]) - EPOCH).dt.total_seconds()
    df["timestamp"] = day + df["timeframe"] / 1000.0  # timeframe = ms since start of the day
    df = df.rename(columns={"sessionId": "session_id", "itemId": "item_id"})
    return df[["session_id", "timestamp", "item_id"]]


# ----------------------------------------------------------------------------
# 2-3. Cleaning
# ----------------------------------------------------------------------------
def keep_recent_sessions(df, fraction):
    """Keep only the most recent `fraction` of sessions (e.g. 1/64 for YooChoose)."""
    if fraction >= 1:
        return df
    start = df.groupby("session_id")["timestamp"].min().sort_values()
    keep = start.index[int(len(start) * (1 - fraction)):]
    return df[df["session_id"].isin(keep)]


def filter_data(df, min_session_len=2, min_item_support=5):
    """Remove short sessions and rare items. Repeat until nothing changes,
    because removing items can make sessions too short and vice versa."""
    while True:
        n_before = len(df)
        item_support = df.groupby("item_id")["session_id"].transform("size")
        df = df[item_support >= min_item_support]
        sess_len = df.groupby("session_id")["item_id"].transform("size")
        df = df[sess_len >= min_session_len]
        if len(df) == n_before:
            return df


# ----------------------------------------------------------------------------
# 4-5. Time-based split
# ----------------------------------------------------------------------------
def time_split(df, test_days, val_days):
    """Split sessions by their END time so the model never trains on the future."""
    end = df.groupby("session_id")["timestamp"].max()
    test_start = end.max() - test_days * 86400
    val_start = test_start - val_days * 86400

    train_ids = end.index[end < val_start]
    val_ids = end.index[(end >= val_start) & (end < test_start)]
    test_ids = end.index[end >= test_start]

    return (
        df[df["session_id"].isin(train_ids)],
        df[df["session_id"].isin(val_ids)],
        df[df["session_id"].isin(test_ids)],
    )


def drop_unseen_items(df, train_items, min_session_len=2):
    """Remove items not seen in training, then drop sessions that became too short."""
    df = df[df["item_id"].isin(train_items)]
    sess_len = df.groupby("session_id")["item_id"].transform("size")
    return df[sess_len >= min_session_len]


# ----------------------------------------------------------------------------
# 6-7. Sessions, samples, id mapping
# ----------------------------------------------------------------------------
def to_sessions(df, item2idx):
    """DataFrame -> list of sessions, each a list of item indices in click order."""
    df = df.sort_values(["session_id", "timestamp"], kind="stable")
    idx = df["item_id"].map(item2idx)
    return idx.groupby(df["session_id"], sort=False).apply(list).tolist()


def make_samples(sessions, max_prefix_len=20):
    """[A,B,C,D] -> ([A],B), ([A,B],C), ([A,B,C],D).
    Prefixes are cut to the last `max_prefix_len` items to save memory."""
    prefixes, targets = [], []
    for s in sessions:
        for t in range(1, len(s)):
            prefixes.append(s[max(0, t - max_prefix_len):t])
            targets.append(s[t])
    return prefixes, targets


def save(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["yoochoose", "diginetica"], default="yoochoose")
    p.add_argument("--path", default=None, help="path to the raw file (default depends on dataset)")
    p.add_argument("--fraction", type=float, default=None,
                   help="fraction of most recent sessions to keep (default: 1/64 yoochoose, 1.0 diginetica)")
    p.add_argument("--min-item-support", type=int, default=5)
    p.add_argument("--test-days", type=float, default=2)
    p.add_argument("--val-days", type=float, default=1)
    p.add_argument("--max-prefix-len", type=int, default=20)
    p.add_argument("--out", default="data/processed")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. load
    print("Loading data...")
    if args.dataset == "yoochoose":
        df = load_yoochoose(args.path or "data/yoochoose-clicks.dat")
        fraction = args.fraction if args.fraction is not None else 1 / 64
    else:
        df = load_diginetica(args.path or "data/train-item-views.csv")
        fraction = args.fraction if args.fraction is not None else 1.0
    print(f"Raw: {len(df):,} clicks, {df['session_id'].nunique():,} sessions")

    # 2. sort by session, then time (stable, so ties keep the original file order)
    df = df.sort_values(["session_id", "timestamp"], kind="stable").reset_index(drop=True)

    # optional: keep only the most recent part of the data
    df = keep_recent_sessions(df, fraction)
    print(f"After keeping recent {fraction:.4f} of sessions: {len(df):,} clicks")

    # 3. remove short sessions / rare items
    df = filter_data(df, min_session_len=2, min_item_support=args.min_item_support)
    print(f"After filtering: {len(df):,} clicks, {df['session_id'].nunique():,} sessions, "
          f"{df['item_id'].nunique():,} items")

    # 4. time-based split
    train, val, test = time_split(df, args.test_days, args.val_days)

    # 5. remove items not in train from val/test
    train_items = set(train["item_id"].unique())
    val = drop_unseen_items(val, train_items)
    test = drop_unseen_items(test, train_items)

    # 7. map item ids to contiguous integers (1..N, 0 = padding)
    item2idx = {item: i + 1 for i, item in enumerate(sorted(train_items))}

    train_s = to_sessions(train, item2idx)
    val_s = to_sessions(val, item2idx)
    test_s = to_sessions(test, item2idx)

    # 6. build (prefix -> next item) samples
    train_xy = make_samples(train_s, args.max_prefix_len)
    val_xy = make_samples(val_s, args.max_prefix_len)
    test_xy = make_samples(test_s, args.max_prefix_len)

    meta = {
        "num_items": len(item2idx) + 1,  # +1 for padding index 0
        "n_train_sessions": len(train_s),
        "n_val_sessions": len(val_s),
        "n_test_sessions": len(test_s),
        "n_train_samples": len(train_xy[1]),
        "n_val_samples": len(val_xy[1]),
        "n_test_samples": len(test_xy[1]),
        "max_prefix_len": args.max_prefix_len,
    }

    save(train_s, out / "train_sessions.pkl")
    save(val_s, out / "val_sessions.pkl")
    save(test_s, out / "test_sessions.pkl")
    save(train_xy, out / "train_samples.pkl")
    save(val_xy, out / "val_samples.pkl")
    save(test_xy, out / "test_samples.pkl")
    save(item2idx, out / "item2idx.pkl")
    save(meta, out / "meta.pkl")

    print("\nDone. Summary:")
    for k, v in meta.items():
        print(f"  {k:>18}: {v:,}")
    print(f"Saved to {out.resolve()}")


if __name__ == "__main__":
    main()