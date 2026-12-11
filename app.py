"""
Streamlit interface for the session-based next-item recommender.

Run from the project root:
    python src/build_artifacts.py      (once)
    streamlit run app.py
"""
import json
import pickle
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))      # the saved models were pickled from these modules
ART = ROOT / "artifacts"
K = 10

st.set_page_config(page_title="Next-item recommender", page_icon="🛒", layout="wide")


# ----------------------------------------------------------------------------
# Loading (cached, so it happens once)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models...")
def load_artifacts():
    def read(name):
        with open(ART / name, "rb") as f:
            return pickle.load(f)
    return {
        "models": read("models.pkl"),
        "info": read("item_info.pkl"),
        "demo": read("demo_sessions.pkl"),
        "config": json.loads((ART / "config.json").read_text()),
    }


@st.cache_resource(show_spinner="Loading GRU4Rec...")
def load_gru(path):
    from gru4rec import GRU4RecRecommender      # imported here so torch is only needed for the GRU
    return GRU4RecRecommender.load(path)


if not (ART / "models.pkl").exists():
    st.error("No saved models found. Run `python src/build_artifacts.py` first, then restart the app.")
    st.stop()

art = load_artifacts()
info, demo, cfg = art["info"], art["demo"], art["config"]
item2idx, idx2item = info["item2idx"], info["idx2item"]

models = dict(art["models"])                   # copy, so we can add the GRU without touching the cache
gru_path = ROOT / cfg["gru"]
if gru_path.exists():
    try:
        models["GRU4Rec"] = load_gru(str(gru_path))
    except Exception as e:                      # e.g. torch not installed
        st.sidebar.warning(f"GRU4Rec could not be loaded: {e}")
else:
    st.sidebar.info(f"GRU4Rec weights not found at {cfg['gru']}")


def recommend(name, prefix, k=K):
    """Top-k (item index, score) pairs from the chosen model."""
    m = models[name]
    if name == "GRU4Rec":
        return m.recommend_with_scores(prefix, k)
    return m.recommend_scored(prefix, k)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.title("Settings")
names = list(models)
default = names.index("GRU4Rec") if "GRU4Rec" in names else names.index("Sequential rules")
model_name = st.sidebar.selectbox("Recommendation model", names, index=default)
st.sidebar.caption(
    "Popularity, Session-Popularity and Item-KNN are baselines. Markov chain, Sequential rules and "
    "PrefixSpan are sequential-pattern methods. GRU4Rec is the neural model."
)
st.sidebar.caption(f"Catalog: {cfg['num_items'] - 1:,} items")

st.title("🛒 Session-based next-item recommendation")
st.write("Given the items a user has clicked so far in one session, predict the next item of interest.")

tab_rec, tab_cmp, tab_about = st.tabs(["Recommend", "Model comparison", "About"])


# ----------------------------------------------------------------------------
# Tab 1: recommend
# ----------------------------------------------------------------------------
with tab_rec:
    mode = st.radio("Session source", ["Sample test session", "Build my own"], horizontal=True)
    prefix, actual = None, None

    if mode == "Sample test session":
        c1, c2 = st.columns(2)
        i = c1.selectbox("Session", range(len(demo)),
                         format_func=lambda j: f"Session {j + 1}  ({len(demo[j])} clicks)")
        session = demo[i]
        n = c2.slider("Clicks the model gets to see", 1, len(session) - 1, min(2, len(session) - 1))
        prefix, actual = session[:n], session[n]
    else:
        st.caption("Enter original item IDs separated by commas, in click order. "
                   f"Some popular IDs to try: {', '.join(str(x) for x in info['popular_ids'][:12])}")
        text = st.text_input("Item IDs", value=", ".join(str(x) for x in info["popular_ids"][:2]))
        ids, bad = [], []
        for tok in text.replace(";", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok.isdigit() and int(tok) in item2idx:
                ids.append(item2idx[int(tok)])
            else:
                bad.append(tok)
        if bad:
            st.warning(f"Not in the catalog (ignored): {', '.join(bad)}")
        prefix = ids or None

    if prefix:
        st.markdown("**Session so far:** " + "  →  ".join(f"`{idx2item[x]}`" for x in prefix))

        recs = recommend(model_name, prefix)
        seen = set(prefix)
        rows = [{
            "Rank": r,
            "Item ID": idx2item[item],
            "Score": round(score, 4),
            "Already clicked": "✓" if item in seen else "",
            "Actual next click": "🎯" if item == actual else "",
        } for r, (item, score) in enumerate(recs, 1)]

        if actual is not None:
            ranked = [item for item, _ in recs]
            if actual in ranked:
                st.success(f"Hit! The user's actual next click (`{idx2item[actual]}`) is at rank {ranked.index(actual) + 1}.")
            else:
                st.error(f"Miss. The user's actual next click was `{idx2item[actual]}`, which is not in the top {K}.")

        st.subheader(f"Top {K} recommendations ({model_name})")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Scores are not comparable across models (probability for the GRU and Markov chain, "
                   "confidence-based for rules, summed similarity for Item-KNN). "
                   "A score of 0 means the item was filled in from popularity because the model found fewer than 10 candidates.")

        with st.expander("Compare all models on this session"):
            table, hit_rank = {}, {}
            for name in models:
                r = recommend(name, prefix)
                table[name] = [("🎯 " if item == actual else "") + str(idx2item[item]) for item, _ in r]
                ranked = [item for item, _ in r]
                hit_rank[name] = ranked.index(actual) + 1 if actual in ranked else "-"
            df = pd.DataFrame(table, index=range(1, K + 1))
            df.index.name = "Rank"
            st.dataframe(df)
            if actual is not None:
                st.write("Rank of the true next item:", ", ".join(f"**{n}**: {v}" for n, v in hit_rank.items()))
    else:
        st.info("Enter at least one valid item ID.")


# ----------------------------------------------------------------------------
# Tab 2: comparison
# ----------------------------------------------------------------------------
with tab_cmp:
    files = sorted((ROOT / "results").glob("results*.json"))
    if not files:
        st.info("No results files found in results/. Run the evaluation scripts first.")
    else:
        cfg_name = Path(cfg["results"]).name
        idx = [f.name for f in files].index(cfg_name) if cfg_name in [f.name for f in files] else 0
        chosen = st.selectbox("Results file", files, index=idx, format_func=lambda p: p.name)
        res = json.loads(chosen.read_text())
        df = pd.DataFrame.from_dict(res, orient="index")
        cols = [c for c in ["HR@10", "MRR@10", "coverage", "train_s", "infer_ms"] if c in df.columns]
        df = df[cols].sort_values("HR@10", ascending=False)
        df.index.name = "Method"

        st.subheader("Test-set results")
        st.dataframe(df.round(4))
        st.caption("HR@10: share of cases where the true next item is in the top 10. "
                   "MRR@10: average of 1/rank of the true item (0 if outside the top 10). "
                   "coverage: share of the catalog ever recommended. train_s: fitting time in seconds; "
                   "infer_ms: milliseconds per recommendation.")
        st.bar_chart(df[["HR@10", "MRR@10"]])

        if chosen.name == cfg_name:
            adir = ROOT / cfg["analysis"]
            csv, fig = adir / "by_length.csv", adir / "hr_by_length.png"
            if csv.exists():
                st.subheader("Accuracy by prefix length")
                st.caption("Columns are the number of clicks the model has seen so far in the session.")
                st.dataframe(pd.read_csv(csv), hide_index=True)
            if fig.exists():
                st.image(str(fig))


# ----------------------------------------------------------------------------
# Tab 3: about
# ----------------------------------------------------------------------------
with tab_about:
    st.markdown("""
**Task.** Predict the next item a user will click, using only the clicks made so far in the current session.

**Data.** YooChoose (RecSys Challenge 2015) click logs. Sessions with a single click and items with fewer than
5 clicks were removed. The data is split **by time** (earlier days for training, the last day for testing),
and test items never seen in training were removed.

**Methods.**
- *Popularity*: always recommends the most-clicked items (the floor).
- *Session-Popularity*: ranks the items already in the session, then fills up with popular items.
- *Item-KNN*: recommends items that co-occur with the session's items (cosine similarity).
- *Markov chain*: P(next item | last item) from adjacent clicks.
- *Sequential rules*: rules a → b where b follows a within a 10-click window, weighted by confidence and distance.
- *PrefixSpan*: frequent sequential patterns turned into rules with multi-item antecedents.
- *GRU4Rec*: a GRU network over item embeddings that predicts the next item at every position in the session.

**Evaluation.** Every test prefix is scored the same way for every method: HitRate@10 and MRR@10.
Repeat clicks on an item already seen in the session are allowed as correct recommendations.
""")
