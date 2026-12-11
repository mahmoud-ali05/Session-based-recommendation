"""
Sequential-pattern recommenders. All share the interface used by evaluate.py:
    model.fit(train_sessions)
    model.recommend(prefix, k=10)        -> list of k item indices, best first
    model.recommend_scored(prefix, k=10) -> list of k (item, score) pairs (used by the app)

If a method finds fewer than k candidates, the list is filled with a fallback
model (e.g. Popularity), so every call returns exactly k items.
model.fallback_rate() tells you how often that happened.

Methods:
  MarkovChain      P(next | last item): adjacent transitions only
  SequentialRules  rules  a -> b  where b comes AFTER a within a window (not necessarily adjacent),
                   scored by confidence and decayed by distance
  PrefixSpanRec    frequent sequential patterns (PrefixSpan) turned into rules
                   {prefix} -> next, so antecedents can have 2+ items
"""
from collections import Counter, defaultdict


# ----------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------
class _PatternBase:
    def __init__(self, fallback=None):
        self.fallback = fallback
        self.n_calls = 0
        self.n_fallback = 0

    def _finish_scored(self, scores, prefix, k):
        """Top-k (item, score) pairs; fill up with the fallback model (score 0.0) if needed."""
        self.n_calls += 1
        recs = sorted(scores.items(), key=lambda x: -x[1])[:k]
        if len(recs) < k:
            self.n_fallback += 1
            if self.fallback is not None:
                have = {item for item, _ in recs}
                for item in self.fallback.recommend(prefix, k):
                    if item not in have:
                        recs.append((item, 0.0))
                        have.add(item)
                        if len(recs) == k:
                            break
        return recs

    def recommend(self, prefix, k=10):
        return [item for item, _ in self.recommend_scored(prefix, k)]

    def fallback_rate(self):
        """Share of recommendation lists that needed at least one fallback item."""
        return self.n_fallback / max(self.n_calls, 1)


def _is_subsequence(sub, seq):
    it = iter(seq)
    return all(x in it for x in sub)


# ----------------------------------------------------------------------------
# 1. First-order Markov chain
# ----------------------------------------------------------------------------
class MarkovChain(_PatternBase):
    name = "Markov chain"

    def __init__(self, fallback=None, min_count=1, top_n=50):
        super().__init__(fallback)
        self.min_count = min_count
        self.top_n = top_n

    def fit(self, sessions):
        counts = defaultdict(Counter)
        for s in sessions:
            for a, b in zip(s, s[1:]):
                counts[a][b] += 1
        self.next = {}
        for a, c in counts.items():
            total = sum(c.values())
            pairs = [(b, n / total) for b, n in c.most_common(self.top_n) if n >= self.min_count]
            if pairs:
                self.next[a] = pairs                 # (next item, P(next | a))
        return self

    def recommend_scored(self, prefix, k=10):
        scores = dict(self.next.get(prefix[-1], ()))
        return self._finish_scored(scores, prefix, k)


# ----------------------------------------------------------------------------
# 2. Sequential rules (a -> b, b after a within a window)
# ----------------------------------------------------------------------------
class SequentialRules(_PatternBase):
    name = "Sequential rules"

    def __init__(self, fallback=None, window=10, min_support=2, top_n=50):
        super().__init__(fallback)
        self.window = window
        self.min_support = min_support    # a rule must occur at least this many times
        self.top_n = top_n

    def fit(self, sessions):
        support = defaultdict(Counter)                       # how often b follows a
        weight = defaultdict(lambda: defaultdict(float))     # same, weighted by 1/distance
        item_count = Counter()
        for s in sessions:
            for pos, b in enumerate(s):
                item_count[b] += 1
                for d in range(1, self.window + 1):
                    if pos - d < 0:
                        break
                    a = s[pos - d]
                    support[a][b] += 1
                    weight[a][b] += 1.0 / d

        self.rules = {}
        for a, targets in weight.items():
            conf = [(b, w / item_count[a]) for b, w in targets.items()
                    if support[a][b] >= self.min_support]
            conf.sort(key=lambda x: -x[1])
            if conf:
                self.rules[a] = conf[:self.top_n]            # (b, confidence of a -> b)
        return self

    def recommend_scored(self, prefix, k=10):
        scores = defaultdict(float)
        recent = prefix[-self.window:]
        for dist, a in enumerate(reversed(recent), start=1):  # dist 1 = last item
            decay = 1.0 / dist
            for b, conf in self.rules.get(a, ()):
                scores[b] += decay * conf
        return self._finish_scored(scores, prefix, k)


# ----------------------------------------------------------------------------
# 3. PrefixSpan (own implementation, no external library needed)
# ----------------------------------------------------------------------------
def prefixspan(sequences, min_support, max_len=3):
    """
    Mine frequent sequential patterns.
    sequences  : list of lists of items (one list per session)
    min_support: minimum number of sessions a pattern must appear in
    max_len    : longest pattern to mine
    Returns a dict {pattern_tuple: support}. Items need not be adjacent.
    """
    results = {}

    def mine(prefix, projected):
        if len(prefix) >= max_len:
            return
        counts = defaultdict(int)
        for seq in projected:
            for item in set(seq):                 # count once per sequence
                counts[item] += 1
        for item, sup in counts.items():
            if sup < min_support:
                continue
            pattern = prefix + (item,)
            results[pattern] = sup
            # keep only what comes after the first occurrence of item
            new_projected = [seq[seq.index(item) + 1:] for seq in projected if item in seq]
            mine(pattern, new_projected)

    mine((), sequences)
    return results


class PrefixSpanRec(_PatternBase):
    """Mine patterns with PrefixSpan, turn each pattern (p1,...,pm, c) into a rule
    {p1..pm} -> c with confidence = support(pattern) / support(prefix).
    A rule fires when its prefix is a subsequence of the session AND its last
    item is the session's last item (suffix matching). Longer prefixes count more."""
    name = "PrefixSpan"

    def __init__(self, fallback=None, min_support=10, max_len=3, max_sessions=None,
                 min_conf=0.0, per_key=200):
        super().__init__(fallback)
        self.min_support = min_support
        self.max_len = max_len
        self.max_sessions = max_sessions
        self.min_conf = min_conf
        self.per_key = per_key

    def fit(self, sessions):
        if self.max_sessions and len(sessions) > self.max_sessions:
            sessions = sessions[-self.max_sessions:]      # most recent sessions
        self.patterns = prefixspan(sessions, self.min_support, self.max_len)

        index = defaultdict(list)                         # last item of prefix -> rules
        for pattern, sup in self.patterns.items():
            if len(pattern) < 2:
                continue
            prefix, nxt = pattern[:-1], pattern[-1]
            conf = sup / self.patterns[prefix]
            if conf >= self.min_conf:
                index[prefix[-1]].append((prefix, nxt, conf))
        self.index = {key: sorted(rules, key=lambda r: -r[2])[:self.per_key]
                      for key, rules in index.items()}
        self.n_rules = sum(len(v) for v in self.index.values())
        return self

    def recommend_scored(self, prefix, k=10):
        scores = defaultdict(float)
        earlier = prefix[:-1]
        for pre, nxt, conf in self.index.get(prefix[-1], ()):
            if len(pre) == 1 or _is_subsequence(pre[:-1], earlier):
                scores[nxt] += conf * len(pre)
        return self._finish_scored(scores, prefix, k)
