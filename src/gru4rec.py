"""
GRU4Rec-style session recommender in PyTorch.

Architecture:  item embedding -> GRU -> linear layer over all items -> softmax
Training:      every session is fed once as a sequence; at EVERY position the model
               predicts the next item (cross-entropy). This is much faster than
               training on one (prefix -> target) sample at a time.
Inference:     recommend_batch(prefixes, k) -> top-k item indices (works with evaluate.py)

Item index 0 is padding and is never recommended.
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate import evaluate


def pick_device(prefer="auto"):
    """Use the GPU if it really works, otherwise the CPU."""
    if prefer != "cpu" and torch.cuda.is_available():
        try:
            (torch.zeros(1, device="cuda") + 1).item()   # fails if this torch build has no kernels for the GPU
            return torch.device("cuda")
        except Exception as e:
            print(f"[warning] CUDA is visible but not usable ({e}). Using the CPU instead.")
    elif prefer == "cuda":
        print("[warning] CUDA is not available in this PyTorch build. Using the CPU instead.")
    return torch.device("cpu")


class GRUNet(nn.Module):
    def __init__(self, num_items, emb_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.emb = nn.Embedding(num_items, emb_dim, padding_idx=0)
        self.gru = nn.GRU(emb_dim, hidden_dim, num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, num_items)

    def encode(self, x):
        """x: (batch, length) item indices -> (batch, length, hidden) session states."""
        h, _ = self.gru(self.drop(self.emb(x)))
        return self.drop(h)


def make_chunks(sessions, max_len):
    """Cut sessions into chunks of at most max_len+1 items (long sessions become several
    chunks that overlap by one item, so no click is lost as a target)."""
    chunks = []
    for s in sessions:
        for start in range(0, len(s) - 1, max_len):
            c = s[start:start + max_len + 1]
            if len(c) >= 2:
                chunks.append(c)
    return chunks


class GRU4RecRecommender:
    name = "GRU4Rec"

    def __init__(self, num_items, emb_dim=128, hidden_dim=256, num_layers=1, dropout=0.25,
                 lr=1e-3, batch_size=256, epochs=20, patience=3, max_len=50,
                 device="auto", seed=42):
        self.num_items = num_items
        self.config = dict(num_items=num_items, emb_dim=emb_dim, hidden_dim=hidden_dim,
                           num_layers=num_layers, dropout=dropout)
        self.lr, self.batch_size, self.epochs = lr, batch_size, epochs
        self.patience, self.max_len, self.seed = patience, max_len, seed

        self.device = pick_device(device)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.net = GRUNet(num_items, emb_dim, hidden_dim, num_layers, dropout).to(self.device)

        # never predict the padding index
        self.pad_mask = torch.zeros(1, num_items, dtype=torch.bool, device=self.device)
        self.pad_mask[0, 0] = True
        self.history = []

    # ------------------------------------------------------------------ training
    def fit(self, train_sessions, val_prefixes=None, val_targets=None):
        dev = self.device
        print(f"Training on {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))

        chunks = make_chunks(train_sessions, self.max_len)
        n = len(chunks)
        L = max(len(c) for c in chunks) - 1
        X = np.zeros((n, L), dtype=np.int64)
        Y = np.zeros((n, L), dtype=np.int64)
        lens = np.zeros(n, dtype=np.int64)
        for i, c in enumerate(chunks):
            m = len(c) - 1
            X[i, :m] = c[:-1]
            Y[i, :m] = c[1:]
            lens[i] = m
        X, Y, lens = (torch.from_numpy(a).to(dev) for a in (X, Y, lens))
        print(f"{n:,} training sequences (max length {L})")

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        best_score, best_state, bad_epochs = -1.0, None, 0

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            self.net.train()
            perm = torch.randperm(n, device=dev)
            total, steps = 0.0, 0
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                length = int(lens[idx].max())
                x, y = X[idx, :length], Y[idx, :length]

                h = self.net.encode(x)
                valid = y != 0
                logits = self.net.out(h[valid])                          # only real positions
                logits = logits.masked_fill(self.pad_mask, float("-inf"))
                loss = F.cross_entropy(logits, y[valid])

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
                total += loss.item()
                steps += 1

            row = {"epoch": epoch, "loss": total / steps}
            msg = f"epoch {epoch:>2}  loss {row['loss']:.4f}"

            if val_prefixes is not None:
                m = evaluate(self, val_prefixes, val_targets, self.num_items, k=10)
                row["val_HR@10"], row["val_MRR@10"] = m["HR@10"], m["MRR@10"]
                msg += f"  val HR@10 {m['HR@10']:.4f}  MRR@10 {m['MRR@10']:.4f}"
                score = m["HR@10"]
                if score > best_score:
                    best_score, bad_epochs = score, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                else:
                    bad_epochs += 1
            self.history.append(row)
            print(msg + f"  ({time.time() - t0:.1f}s)")

            if val_prefixes is not None and bad_epochs >= self.patience:
                print(f"No improvement for {self.patience} epochs -> early stop.")
                break

        if best_state is not None:
            self.net.load_state_dict(best_state)
            print(f"Restored the best epoch (val HR@10 = {best_score:.4f})")
        return self

    # ----------------------------------------------------------------- inference
    @torch.no_grad()
    def recommend_batch(self, prefixes, k=10):
        self.net.eval()
        B = len(prefixes)
        lens = [len(p) for p in prefixes]
        x = np.zeros((B, max(lens)), dtype=np.int64)
        for i, p in enumerate(prefixes):
            x[i, :len(p)] = p
        x = torch.from_numpy(x).to(self.device)
        lens_t = torch.tensor(lens, device=self.device)

        h = self.net.encode(x)                                   # (B, L, hidden)
        last = h[torch.arange(B, device=self.device), lens_t - 1]  # state after the last real click
        logits = self.net.out(last).masked_fill(self.pad_mask, float("-inf"))
        return torch.topk(logits, k, dim=1).indices.cpu().tolist()

    def recommend(self, prefix, k=10):
        return self.recommend_batch([prefix], k)[0]

    @torch.no_grad()
    def recommend_with_scores(self, prefix, k=10):
        """Top-k items with softmax probabilities (handy for the Streamlit app)."""
        self.net.eval()
        x = torch.tensor([prefix], dtype=torch.long, device=self.device)
        logits = self.net.out(self.net.encode(x)[:, -1]).masked_fill(self.pad_mask, float("-inf"))
        probs = torch.softmax(logits, dim=1)[0]
        top = torch.topk(probs, k)
        return list(zip(top.indices.cpu().tolist(), top.values.cpu().tolist()))

    # ---------------------------------------------------------------- save / load
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.net.state_dict(), "config": self.config,
                    "max_len": self.max_len}, path)

    @classmethod
    def load(cls, path, device="auto"):
        ckpt = torch.load(path, map_location="cpu")
        model = cls(device=device, max_len=ckpt.get("max_len", 50), **ckpt["config"])
        model.net.load_state_dict(ckpt["state"])
        model.net.eval()
        return model
