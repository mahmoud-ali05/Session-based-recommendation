"""
Baseline recommenders. All share the same interface:
    model.fit(train_sessions)            (ItemKNN also needs num_items)
    model.recommend(prefix, k=10)         -> list of k item indices, best first
    model.recommend_scored(prefix, k=10)  -> list of k (item, score) pairs (used by the app)
Item indices start at 1 (0 is padding).
"""
from collections import Counter

import numpy as np
import scipy.sparse as sp


class Popularity:
    """Always recommend the k most-clicked items in the training data (the floor)."""
    name = "Popularity"

    def fit(self, sessions, top_n=100):
        self.counts = Counter(i for s in sessions for i in s)
        self.total = sum(self.counts.values())
        self.top = [i for i, _ in self.counts.most_common(top_n)]
        return self

    def recommend(self, prefix, k=10):
        return self.top[:k]

    def recommend_scored(self, prefix, k=10):
        """Score = share of all training clicks."""
        return [(i, self.counts[i] / self.total) for i in self.top[:k]]


class SessionPopularity:
    """Rank items by how often they appear in the CURRENT session (ties broken by
    global popularity), then fill the rest of the list with globally popular items."""
    name = "Session-Popularity"

    def fit(self, sessions, top_n=100):
        self.counts = Counter(i for s in sessions for i in s)
        self.top = [i for i, _ in self.counts.most_common(top_n)]
        return self

    def recommend(self, prefix, k=10):
        return [i for i, _ in self.recommend_scored(prefix, k)]

    def recommend_scored(self, prefix, k=10):
        """Score = share of the session's clicks on that item (0.0 for filled-in popular items)."""
        in_session = Counter(prefix)
        ranked = sorted(in_session, key=lambda i: (-in_session[i], -self.counts.get(i, 0)))[:k]
        recs = [(i, in_session[i] / len(prefix)) for i in ranked]
        for i in self.top:
            if len(recs) >= k:
                break
            if i not in in_session:
                recs.append((i, 0.0))
        return recs


class ItemKNN:
    """Item-item co-occurrence with cosine similarity.
    Two items are similar if they appear in the same sessions. The score of a
    candidate is the sum of its similarity to every item in the current session.
    last_n: only use the last n items of the session (None = use all)."""
    name = "Item-KNN"

    def __init__(self, last_n=None):
        self.last_n = last_n

    def fit(self, sessions, num_items):
        rows, cols = [], []
        for r, s in enumerate(sessions):
            unique = set(s)
            rows.extend([r] * len(unique))
            cols.extend(unique)
        S = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(sessions), num_items))

        C = (S.T @ S).tocsr()                       # co-occurrence counts (items x items)
        n_sessions = np.asarray(C.diagonal())       # in how many sessions each item appears
        C.setdiag(0)                                # an item is not its own neighbour
        C.eliminate_zeros()

        inv = 1.0 / np.sqrt(np.maximum(n_sessions, 1))
        D = sp.diags(inv)
        self.sim = (D @ C @ D).tocsr()              # cosine similarity

        # tiny popularity bonus: used only to break ties and to fill the list
        # when the session has fewer than k neighbours
        self.pop_bonus = n_sessions / max(n_sessions.max(), 1) * 1e-9
        self.num_items = num_items
        return self

    def _scores(self, prefix):
        items = prefix[-self.last_n:] if self.last_n else prefix
        scores = np.asarray(self.sim[items].sum(axis=0)).ravel() + self.pop_bonus
        scores[0] = -np.inf                         # never recommend the padding index
        return scores

    def recommend(self, prefix, k=10):
        scores = self._scores(prefix)
        top = np.argpartition(-scores, k)[:k]
        return top[np.argsort(-scores[top])].tolist()

    def recommend_scored(self, prefix, k=10):
        """Score = summed cosine similarity to the session's items."""
        scores = self._scores(prefix)
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]
