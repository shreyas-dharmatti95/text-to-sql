"""
STEP 20 — Embedding features: does MEANING-based matching add anything to BM25 and value hits?

BM25 (step 06) matches WORDS. It can't see that "female" and a column called `gender` are related,
or that "youngest" points to `birth_date`. A sentence-embedding model maps texts with similar
meaning to nearby vectors, so it can:

    column ──embed_document()──► text ──encoder──► vector e_c  (once per database, cached)
    question (+ evidence) ───────────────encoder──► vector e_q  (once per question, cached)
                                                     score = cos(e_q, e_c)

No training: an off-the-shelf model (default BAAI/bge-small-en-v1.5, 33M parameters, 384-dim).

New feature columns (one row per question × column), all comparable across databases:
    emb_q, emb_qe, emb_ev     cosine of the column with the question / question + evidence / evidence
    *_rank, *_z               rank (1 = best) and z-score within the question
    emb_qe_gap                cosine minus the best cosine in the question (0 for the top column)
    emb_tbl_max_qe            best emb_qe in the column's table
    emb_tbl_rank_qe           rank of the column's table by that best cosine

Output: outputs/data/emb_feat_<tag>.parquet  — deliberately NOT named feat_*, so steps 09–15 do
        NOT pick it up automatically: the level-1 and level-2 results stay frozen until step 21
        shows the features help.

Run:  pip install sentence-transformers                    (once; downloads the model on first run)
      python 20_embed_features.py --split train            (BIRD train: ~9.4k questions)
      python 20_embed_features.py                          (dev)
      python 20_embed_features.py --no-evidence            (as if users gave no hints → _noev)
      python 20_embed_features.py --model intfloat/e5-small-v2
      python 20_embed_features.py --model lsa              (stand-in TF-IDF + SVD encoder, no download;
                                                            only for testing the code, NOT for results)
"""
from __future__ import annotations

import pickle
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.panel import Panel

import config
from common import (console, evaluate_ranking, explain, header, load_schemas, parse_args, print_df,
                    save_fig, seed_everything)
from text_features import column_document


def _extra(p):
    p.add_argument("--model", default="BAAI/bge-small-en-v1.5",
                   help="sentence-transformers model name, or 'lsa' for the offline stand-in")
    p.add_argument("--qid", type=int, default=89, help="question to walk through")
    p.add_argument("--batch", type=int, default=64, help="encoder batch size")


args = parse_args("Sentence-embedding features", extra=_extra)
seed_everything()
keys = ["question_id", "table", "column"]
SLUG = re.sub(r"[^a-z0-9]+", "-", args.model.lower()).strip("-")

# Models expect different prefixes on queries vs documents (from their model cards)
PREFIXES = {"bge": ("Represent this sentence for searching relevant passages: ", ""),
            "e5": ("query: ", "passage: ")}
q_prefix, d_prefix = next((v for k, v in PREFIXES.items() if k in args.model.lower()), ("", ""))

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
cand_path = config.TABLE_DIR / f"candidates_{args.split}.parquet"
labels_path = config.TABLE_DIR / f"labels_{args.split}.parquet"
for p in (cand_path, labels_path):
    if not p.exists():
        console.print(f"[red]Missing {p.relative_to(config.ROOT)}. Run 03 and 04 "
                      f"{'--split ' + args.split if args.split != 'dev' else ''} first.[/red]")
        raise SystemExit(1)
cand = pd.read_parquet(cand_path)
labels = pd.read_parquet(labels_path).set_index("question_id")
if args.no_evidence:
    labels["evidence"] = ""
    console.print("[yellow]--no-evidence: evidence hints are ignored; output tagged _noev[/yellow]")
schemas = load_schemas(args.split)
values_path = config.TABLE_DIR / f"values_{args.split}.pkl"
values = pickle.loads(values_path.read_bytes()) if values_path.exists() else {}
if not values:
    console.print(f"[yellow]No {values_path.name}: column texts will have no example values.[/yellow]")
bm25_path = config.TABLE_DIR / f"feat_bm25_{args.tag}.parquet"
bm25 = pd.read_parquet(bm25_path)[keys + ["bm25_qe"]] if bm25_path.exists() else None


def readable(name: str) -> str:
    """'FreeMealCount_K12' → 'Free Meal Count K12' (embeddings read words, not identifiers)."""
    name = re.sub(r"[_\-]+", " ", name)
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def embed_document(c, cv) -> str:
    """One column as a short sentence-like text: names, descriptions, a few example values."""
    parts = [f"{readable(c.table)} . {readable(c.name)}"]
    for extra in (c.expanded_name, c.description, c.value_description):
        if extra and extra.lower() not in " ".join(parts).lower():
            parts.append(extra)
    if cv is not None and cv.samples and not cv.is_long_text:
        parts.append("examples: " + ", ".join(str(s)[:30] for s in cv.samples[:3]))
    return " | ".join(parts)[:600]


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------
class LSAEncoder:
    """TF-IDF + truncated SVD, fitted on this split's texts. Runs offline; a stand-in for testing only."""
    name = "lsa (TF-IDF + SVD, testing stand-in)"

    def __init__(self, corpus: list[str]):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.tfidf = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=50_000)
        X = self.tfidf.fit_transform(corpus)
        self.svd = TruncatedSVD(n_components=min(256, X.shape[1] - 1), random_state=config.SEED).fit(X)

    def encode(self, texts: list[str]) -> np.ndarray:
        v = self.svd.transform(self.tfidf.transform(texts))
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


class STEncoder:
    def __init__(self, model_name: str):
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError:
            console.print("[red]sentence-transformers is not installed:  pip install sentence-transformers[/red]")
            raise SystemExit(1)
        self.device = ("mps" if torch.backends.mps.is_available()
                       else "cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=self.device)
        self.name = f"{model_name} on {self.device}"

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=args.batch, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 500, convert_to_numpy=True)


# ---------------------------------------------------------------------------
header("20.1  What gets embedded")
col_text = {}                                    # (db, table_lower, column_lower) → document text
for db_id, s in schemas.items():
    db_vals = values.get(db_id, {})
    for c in s.columns:
        col_text[(db_id,) + c.key] = embed_document(c, db_vals.get(c.key))
q_text = {qid: r.question for qid, r in labels.iterrows()}
qe_text = {qid: (r.question + " " + r.evidence).strip() for qid, r in labels.iterrows()}
ev_text = {qid: r.evidence for qid, r in labels.iterrows() if r.evidence}

qid = args.qid if args.qid in labels.index else int(labels.sample(1, random_state=4).index[0])
ex = labels.loc[qid]
gold, content = set(ex.gold_columns), set(ex.gold_content_columns)
mark = lambda k: "★ content" if k in content else ("☆ join" if k in gold else "")
rows = [{"column": f"{c.table}.{c.name}", "gold?": mark(f"{c.table.lower()}.{c.name.lower()}"),
         "BM25 document (06)": column_document(c)[:45],
         "embedding document (here)": col_text[(ex.db_id,) + c.key][:75]}
        for c in schemas[ex.db_id].columns]
rows = sorted(rows, key=lambda r: r["gold?"] == "")[:10]
print_df(pd.DataFrame(rows), f"column texts in '{ex.db_id}' (gold columns first)", max_width=75)
print_df(pd.DataFrame([
    {"": "databases", "count": len(schemas)}, {"": "column documents", "count": len(col_text)},
    {"": "questions", "count": len(labels)}, {"": "questions with evidence", "count": len(ev_text)},
    {"": "candidate rows to score", "count": len(cand)}]), f"split '{args.tag}'")
explain("The embedding text adds readable names (FreeMealCount → Free Meal Count) and up to 3 example\n"
        "values, which BM25's document doesn't have: an embedding can relate 'Pune' to a city column\n"
        "even when the word 'city' never appears in the question.")

# ---------------------------------------------------------------------------
header("20.2  Encoding (cached, so re-runs are instant)")
t0 = time.time()
if args.model == "lsa":
    encoder = LSAEncoder(list(col_text.values()) + list(qe_text.values()))
else:
    encoder = STEncoder(args.model)
cache_path = config.TABLE_DIR / f"emb_cache_{SLUG}.pkl"
cache = pickle.loads(cache_path.read_bytes()) if cache_path.exists() and args.model != "lsa" else {}
want = ([d_prefix + t for t in col_text.values()] +
        [q_prefix + t for t in list(q_text.values()) + list(qe_text.values()) + list(ev_text.values())])
todo = sorted({t for t in want if t not in cache})
console.print(f"encoder: [bold]{encoder.name}[/bold]   texts: {len(set(want)):,}   "
              f"already cached: {len(set(want)) - len(todo):,}   to encode: {len(todo):,}")
if todo:
    t1 = time.time()
    vecs = encoder.encode(todo)
    cache.update({t: v.astype(np.float16) for t, v in zip(todo, vecs)})
    console.print(f"encoded {len(todo):,} texts in {time.time() - t1:.0f}s "
                  f"({len(todo) / max(time.time() - t1, 1e-9):.0f} texts/s), dim = {vecs.shape[1]}")
    if args.model != "lsa":
        cache_path.write_bytes(pickle.dumps(cache))
vec = lambda t: cache[t].astype(np.float32)

# ---------------------------------------------------------------------------
header("20.3  Computing the features for every (question, column) row")
cand["_k"] = list(zip(cand.db_id, cand["table"].str.lower(), cand["column"].str.lower()))
out = {f: np.zeros(len(cand), dtype=np.float32) for f in ("emb_q", "emb_qe", "emb_ev")}
col_vecs = {}
for db_id in cand.db_id.unique():
    ks = [k for k in col_text if k[0] == db_id]
    col_vecs[db_id] = (ks, np.stack([vec(d_prefix + col_text[k]) for k in ks]))
for qid_, idx in cand.groupby("question_id").indices.items():
    ks, M = col_vecs[labels.at[qid_, "db_id"]]
    pos = {k: i for i, k in enumerate(ks)}
    rows_ = [pos[cand["_k"].iat[i]] for i in idx]
    for f, texts in (("emb_q", q_text), ("emb_qe", qe_text), ("emb_ev", ev_text)):
        if qid_ in texts:                                   # no evidence → emb_ev stays 0
            out[f][idx] = (M @ vec(q_prefix + texts[qid_]))[rows_]
for f in out:
    cand[f] = out[f]

g = cand.groupby("question_id")
for f in ("emb_q", "emb_qe", "emb_ev"):
    cand[f"{f}_rank"] = g[f].rank(ascending=False, method="min")
    std = g[f].transform("std").replace(0, np.nan)
    cand[f"{f}_z"] = ((cand[f] - g[f].transform("mean")) / std).fillna(0.0)
cand["emb_qe_gap"] = cand.emb_qe - g.emb_qe.transform("max")
cand["emb_tbl_max_qe"] = cand.groupby(["question_id", "table"]).emb_qe.transform("max")
cand["emb_tbl_rank_qe"] = cand.groupby("question_id").emb_tbl_max_qe.rank(ascending=False, method="dense")
new_cols = [c for c in cand.columns if c.startswith("emb_")]
console.print(f"{len(new_cols)} features for {len(cand):,} rows   (total time so far {time.time() - t0:.0f}s)")

show = cand[cand.question_id == qid].copy()
if bm25 is not None:
    show = show.merge(bm25, on=keys, how="left")
show["gold?"] = [mark(f"{t.lower()}.{c.lower()}") for t, c in zip(show["table"], show["column"])]
console.print(Panel(f"[bold yellow]Q:[/bold yellow] {ex.question}\n[bold cyan]evidence:[/bold cyan] "
                    f"{ex.evidence or '(none)'}", expand=False))
cols_show = ["table", "column", "gold?", "emb_qe", "emb_qe_rank", "emb_qe_z"] + \
            (["bm25_qe"] if bm25 is not None else [])
top = show.sort_values("emb_qe", ascending=False)
top = pd.concat([top.head(10), top.iloc[10:][top.iloc[10:]["gold?"] != ""]])
print_df(top[cols_show].astype({c: float for c in cols_show[3:]}).round(3), f"question {qid}: top 10 by embedding, then any gold column below",
         highlight_col="gold?")

# ---------------------------------------------------------------------------
header("20.4  Do the features separate needed from unneeded columns?")
summ = cand.groupby("label_graded")[["emb_q", "emb_qe", "emb_ev", "emb_qe_z", "emb_qe_rank"]].mean().astype(float).round(3)
summ.index = summ.index.map({0: "0 not used", 1: "1 join-only", 2: "2 content"})
print_df(summ.reset_index(), "mean value by label")
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
colors = {0: "#B3B3B3", 1: "#EF9F27", 2: "#1D9E75"}
for lab, nm in [(0, "not used"), (1, "join-only"), (2, "content")]:
    sel = cand.label_graded == lab
    axes[0].hist(cand.loc[sel, "emb_qe_z"].clip(-3, 6), bins=40, alpha=0.6, density=True, color=colors[lab], label=nm)
    axes[1].hist(cand.loc[sel, "emb_qe_rank"].clip(upper=60), bins=30, alpha=0.6, density=True,
                 color=colors[lab], label=nm)
axes[0].set_title("emb_qe z-score within question")
axes[1].set_title("rank within question by emb_qe (clipped at 60)")
axes[1].set_xlabel("rank (1 = best)")
for a in axes:
    a.legend()
save_fig(fig, f"20_embed_separation_{args.tag}")

# ---------------------------------------------------------------------------
header("20.5  Embeddings as a ranker on their own, vs BM25 (no training)")
ks = [1, 3, 5, 10, 15, 20, 30, 40, 60]
rankers = [("emb_q", "emb_q"), ("emb_qe", "emb_qe")]
if bm25 is not None:
    cand = cand.merge(bm25, on=keys, how="left")
    rankers.append(("bm25_qe (step 06)", "bm25_qe"))
curves, summary = {}, []
for nm, col in rankers:
    tab, need = evaluate_ranking(cand, col, ks, gold="content", seed=config.SEED)
    curves[nm] = tab
    t = tab.set_index("k")
    summary.append({"ranker": nm, "FullCov@5": t.loc[5, "FullCov@k"], "FullCov@10": t.loc[10, "FullCov@k"],
                    "FullCov@20": t.loc[20, "FullCov@k"], "Recall@10": t.loc[10, "Recall@k"],
                    "k for 90% of questions": int(np.ceil(need.quantile(0.9)))})
print_df(pd.DataFrame(summary), "content gold columns only (join keys are the FK fill's job)")
fig, ax = plt.subplots(figsize=(8.5, 4.6))
style = {"emb_q": ("#534AB7", "--"), "emb_qe": ("#534AB7", "-"), "bm25_qe (step 06)": ("#1D9E75", "-")}
for nm, tab in curves.items():
    c, ls = style[nm]
    ax.plot(tab.k, tab["FullCov@k"], ls, marker="o", ms=3, color=c, label=nm)
ax.set_xlabel("k = columns kept")
ax.set_ylabel("FullCov@k (content columns)")
ax.set_ylim(0, 1.02)
ax.set_title(f"Embedding vs word overlap as a ranker ({args.tag}, no training)")
ax.legend()
save_fig(fig, f"20_embed_as_ranker_{args.tag}")
explain("Beating BM25 here is NOT required. What matters is whether embeddings find DIFFERENT\n"
        "columns (20.6): a feature that is weaker alone can still help the trained model.")

# ---------------------------------------------------------------------------
if bm25 is not None:
    header("20.6  Complementarity: does the embedding see what BM25 can't?")
    cont = cand[cand.label_graded == 2].copy()
    cont["bm25_rank"] = cand.groupby("question_id").bm25_qe.rank(ascending=False, method="min").loc[cont.index]
    blind = cont[cont.bm25_qe == 0]
    rows = [{"content gold columns": "all", "count": len(cont),
             "top 10 by BM25": f"{(cont.bm25_rank <= 10).mean():.0%}",
             "top 10 by embedding": f"{(cont.emb_qe_rank <= 10).mean():.0%}"},
            {"content gold columns": "BM25 = 0 (no shared word)", "count": len(blind),
             "top 10 by BM25": f"{(blind.bm25_rank <= 10).mean():.0%}",
             "top 10 by embedding": f"{(blind.emb_qe_rank <= 10).mean():.0%}"}]
    print_df(pd.DataFrame(rows), "share of gold columns each ranker puts in its top 10")
    within = cand.groupby("question_id")[["emb_qe", "bm25_qe"]].corr(method="spearman").xs("bm25_qe", level=1)
    console.print(f"Spearman correlation of emb_qe and bm25_qe within a question: "
                  f"median [bold]{within.emb_qe.median():.2f}[/bold] (1 = same ranking, 0 = unrelated)")
    ex_rows = []
    for _, r in blind.sort_values("emb_qe_rank").head(6).iterrows():
        q = labels.loc[r.question_id]
        ex_rows.append({"question": q.question[:55], "gold column": f"{r.table}.{r.column}",
                        "rank by embedding": int(r.emb_qe_rank), "rank by BM25": int(r.bm25_rank)})
    print_df(pd.DataFrame(ex_rows), "BM25-blind gold columns the embedding ranks highest", max_width=60)
    explain("If the embedding puts a real share of BM25-blind columns in its top 10, and the two\n"
            "rankings are far from identical, the trained model has new information to use.\n"
            "Whether that turns into coverage is step 21's question.")

# ---------------------------------------------------------------------------
out_path = config.TABLE_DIR / f"emb_feat_{args.tag}.parquet"
cand[keys + new_cols].to_parquet(out_path, index=False)
console.print(f"\n[bold green]✅ saved {len(new_cols)} embedding features ({encoder.name}) → "
              f"{out_path.relative_to(config.ROOT)}[/bold green]")
if args.model == "lsa":
    console.print("[yellow]These are stand-in LSA features: use them to test step 21, not to report results.[/yellow]")
