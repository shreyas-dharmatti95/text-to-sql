"""
STEP 6 — First real features: BM25 word-overlap scores.

For every (question, column) row we compute how well the question's words (and the
evidence's words) match the column's "document" (its names + descriptions).

    schema column ──column_document()──► text ──tokenize()──► words ─┐
                                                                    ├─► BM25 ─► score
    question / evidence ─────────────────────────tokenize()──► words ─┘

New feature columns (one row per question × column):
    bm25_q        question  vs full document (names + descriptions)
    bm25_ev       evidence  vs full document
    bm25_qe       question + evidence together vs full document
    bm25_name_q   question  vs name-only document (table, column, expanded name)
    bm25_name_ev  evidence  vs name-only document
    *_rank        rank of the column within its question (1 = best)
    *_z           z-score within its question (raw scores aren't comparable across databases)

We also use BM25 directly as a ranker (no training) to see how far plain word overlap gets.

Output: outputs/data/feat_bm25_<split>.parquet   (keyed by question_id, table, column)

Run:  python 06_features_bm25.py              (needs steps 3–4 first)
      python 06_features_bm25.py --qid 89     (walk through a specific question)
      python 06_features_bm25.py --no-evidence (as if users gave no hints → feat_bm25_<split>_noev)
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.panel import Panel

import config
from common import (console, evaluate_ranking, explain, header, load_schemas, parse_args,
                    print_df, print_sql, save_fig, seed_everything)
from text_features import BM25, column_document, tokenize, tokenize_stages

args = parse_args("BM25 features",
                  extra=lambda p: p.add_argument("--qid", type=int, default=89,
                                                 help="question to walk through"))
seed_everything()

cand_path = config.TABLE_DIR / f"candidates_{args.split}.parquet"
labels_path = config.TABLE_DIR / f"labels_{args.split}.parquet"
for p in (cand_path, labels_path):
    if not p.exists():
        console.print(f"[red]Missing {p}. Run 03 and 04 first.[/red]")
        raise SystemExit(1)
cand = pd.read_parquet(cand_path)
if "label_graded" not in cand:
    console.print("[red]candidates file is from an older 04. Re-run 03 and 04 first.[/red]")
    raise SystemExit(1)
labels = pd.read_parquet(labels_path).set_index("question_id")
if args.no_evidence:
    labels["evidence"] = ""
    console.print("[yellow]--no-evidence: evidence hints are ignored; output tagged _noev[/yellow]")
schemas = load_schemas(args.split)

qid = args.qid if args.qid in labels.index else int(labels.sample(1, random_state=4).index[0])
ex = labels.loc[qid]
ex_schema = schemas[ex.db_id]
ex_gold = set(ex.gold_columns)
ex_content = set(ex.gold_content_columns)


def mark(key: str) -> str:
    return "★ content" if key in ex_content else ("☆ join" if key in ex_gold else "")


# ---------------------------------------------------------------------------
header("6.1  The tokenizer: text → words, stage by stage",
       "The SAME tokenizer runs on column documents, questions and evidence, so words can match.")
demo_cols = sorted(ex_schema.columns, key=lambda c: -len(c.name))[:1] + \
            [c for c in ex_schema.columns if "_" in c.name or any(ch.isupper() for ch in c.name[1:])][:1]
for text, title in [(ex.question, "question"), (ex.evidence or "(no evidence)", "evidence")] + \
                   [(f"{c.table} {c.name}", f"column name {c.table}.{c.name}") for c in demo_cols]:
    print_df(pd.DataFrame([{"stage": s, "result": str(v)} for s, v in tokenize_stages(text)]),
             f"tokenizing the {title}", max_width=100)
explain("Splitting names (avg_score → avg score) and stemming plurals (students → student)\n"
        "is what lets 'students' in a question match a column called 'StudentID'.")

# ---------------------------------------------------------------------------
header(f"6.2  Column documents of '{ex.db_id}'",
       "Each column becomes a small text: table + column + expanded name + description + value description.")
doc_rows = []
for c in ex_schema.columns:
    key = f"{c.table.lower()}.{c.name.lower()}"
    if key in ex_gold or len(doc_rows) < 6:
        toks = tokenize(column_document(c))
        doc_rows.append({"column": f"{c.table}.{c.name}", "gold?": mark(key),
                         "document text": column_document(c)[:70],
                         "tokens": " ".join(toks)[:60], "len": len(toks)})
print_df(pd.DataFrame(doc_rows), "some column documents (gold columns always shown)",
         max_rows=20, max_width=70)

docs_ex = {(c.table.lower(), c.name.lower()): tokenize(column_document(c)) for c in ex_schema.columns}
bm_ex = BM25(docs_ex)
console.print(f"documents N = {bm_ex.N},  average length = {bm_ex.avgdl:.1f} words")
common_words = pd.DataFrame(bm_ex.df.most_common(10), columns=["word", "in how many column docs"])
common_words["IDF"] = common_words.word.map(lambda w: round(bm_ex.idf(w), 2))
print_df(common_words, "most common words in this database (low IDF = weak evidence)")
explain("A word that appears in many column documents (low IDF) tells us little.\n"
        "A word that appears in one or two (high IDF) is strong evidence for those columns.")

# ---------------------------------------------------------------------------
header(f"6.3  Walkthrough: question {qid}", "★ = content column (label 2), ☆ = join-only (label 1)")
console.print(Panel(f"[bold yellow]Q:[/bold yellow] {ex.question}\n[bold cyan]evidence:[/bold cyan] "
                    f"{ex.evidence or '(none)'}", expand=False))
print_sql(ex.SQL)
q_tok, e_tok = tokenize(ex.question), tokenize(ex.evidence)
console.print(f"question words: {q_tok}\nevidence words: {e_tok}\n")

for name, toks in [("question", q_tok), ("evidence", e_tok)]:
    sc = bm_ex.score(toks)
    ranked = sorted(sc.items(), key=lambda kv: -kv[1])
    rank_of = {k: i + 1 for i, (k, _) in enumerate(ranked)}
    top = [{"rank": rank_of[k], "column": f"{k[0]}.{k[1]}", "BM25": round(v, 2),
            "gold?": mark(f"{k[0]}.{k[1]}")} for k, v in ranked[:10]]
    missed = [{"rank": rank_of[tuple(g.split(".", 1))], "column": g,
               "BM25": round(sc[tuple(g.split(".", 1))], 2), "gold?": mark(g)}
              for g in sorted(ex_gold, key=lambda g: rank_of[tuple(g.split(".", 1))])
              if rank_of[tuple(g.split(".", 1))] > 10]
    print_df(pd.DataFrame(top + missed), f"ranking by {name} words (top 10, then gold columns below it)",
             highlight_col="gold?")

for g in sorted(ex_content):
    key = tuple(g.split(".", 1))
    br = bm_ex.explain(q_tok + e_tok, key)
    console.print(f"[bold]{g}[/bold]  document words: {' '.join(docs_ex[key])[:90]}")
    if br.empty:
        console.print("   [red]no word overlap at all → BM25 = 0 (needs another feature)[/red]\n")
    else:
        print_df(br, f"why {g} scores what it does (question + evidence words)")
explain("BM25 only sees NAMES and DESCRIPTIONS. Columns whose relevance lives in the DATA\n"
        "(a value like 'east Bohemia') or that are join keys get little or no score here.")

# ---------------------------------------------------------------------------
header("6.4  Computing BM25 features for every (question, column) row")
t0 = time.time()
index = {}                                   # db_id -> (BM25 full, BM25 name-only)
for db_id, s in schemas.items():
    full = {(c.table.lower(), c.name.lower()): tokenize(column_document(c)) for c in s.columns}
    name = {(c.table.lower(), c.name.lower()): tokenize(column_document(c, name_only=True)) for c in s.columns}
    index[db_id] = (BM25(full), BM25(name))

feat_names = ["bm25_q", "bm25_ev", "bm25_qe", "bm25_name_q", "bm25_name_ev"]
keys = list(zip(cand["table"].str.lower(), cand["column"].str.lower()))
cand["_key"] = keys
out = {f: np.zeros(len(cand)) for f in feat_names}
for qid_, idx in cand.groupby("question_id").indices.items():
    q = labels.loc[qid_]
    full, name = index[q.db_id]
    qt, et = tokenize(q.question), tokenize(q.evidence)
    scores = {"bm25_q": full.score(qt), "bm25_ev": full.score(et), "bm25_qe": full.score(qt + et),
              "bm25_name_q": name.score(qt), "bm25_name_ev": name.score(et)}
    for f in feat_names:
        sc = scores[f]
        out[f][idx] = [sc[cand["_key"].iat[i]] for i in idx]
for f in feat_names:
    cand[f] = out[f]

# Within-question normalisation: rank (1 = best) and z-score
g = cand.groupby("question_id")
for f in ["bm25_q", "bm25_ev", "bm25_qe", "bm25_name_q"]:
    cand[f"{f}_rank"] = g[f].rank(ascending=False, method="min")
    std = g[f].transform("std").replace(0, np.nan)
    cand[f"{f}_z"] = ((cand[f] - g[f].transform("mean")) / std).fillna(0.0)
new_cols = [c for c in cand.columns if c.startswith("bm25_")]
console.print(f"computed {len(new_cols)} features for {len(cand):,} rows in {time.time() - t0:.1f}s")
print_df(cand[cand.question_id == qid].sort_values("bm25_qe", ascending=False)
         [["table", "column", "label_graded", "bm25_q", "bm25_ev", "bm25_qe", "bm25_qe_rank", "bm25_qe_z"]]
         .round(2).head(12), f"the new X columns for question {qid} (top 12 by bm25_qe)",
         highlight_col="label_graded")

# ---------------------------------------------------------------------------
header("6.5  Do the features separate needed from unneeded columns?")
summ = cand.groupby("label_graded")[["bm25_q", "bm25_ev", "bm25_qe", "bm25_name_q"]].agg(
    lambda s: f"{s.mean():.2f} (zero {(s == 0).mean():.0%})")
summ.index = summ.index.map({0: "0 not used", 1: "1 join-only", 2: "2 content"})
print_df(summ.reset_index(), "mean score (share of rows with score 0), by label")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
colors = {0: "#B3B3B3", 1: "#EF9F27", 2: "#1D9E75"}
for lab, nm in [(0, "not used"), (1, "join-only"), (2, "content")]:
    vals = cand.loc[cand.label_graded == lab, "bm25_qe"]
    axes[0].hist(np.log1p(vals), bins=40, alpha=0.6, density=True, color=colors[lab], label=nm)
    axes[1].hist(cand.loc[cand.label_graded == lab, "bm25_qe_rank"].clip(upper=60), bins=30, alpha=0.6,
                 density=True, color=colors[lab], label=nm)
axes[0].set_title("log(1 + bm25_qe) by label")
axes[1].set_title("rank within question (bm25_qe), clipped at 60")
axes[1].set_xlabel("rank (1 = best)")
for a in axes:
    a.legend()
save_fig(fig, f"06_bm25_separation_{args.tag}")
explain("If BM25 is useful, content columns (green) should sit to the right in the left plot\n"
        "(higher scores) and to the left in the right plot (better ranks). Overlap = what the\n"
        "other features and the model must sort out.")

# ---------------------------------------------------------------------------
header("6.6  BM25 as a ranker on its own (no training yet)",
       "Sort each question's columns by one score; measure coverage. Content-only = ranker's own job.")
ks = [1, 3, 5, 10, 15, 20, 30, 40, 60]
cand["score_random"] = 0.0
rankers = [("random", "score_random"), ("bm25_name_q", "bm25_name_q"), ("bm25_q", "bm25_q"),
           ("bm25_ev", "bm25_ev"), ("bm25_qe", "bm25_qe")]
curves, summary = {}, []
for label_, col in rankers:
    tab, need = evaluate_ranking(cand, col, ks, gold="content", seed=config.SEED)
    tab_all, need_all = evaluate_ranking(cand, col, ks, gold="any", seed=config.SEED)
    curves[label_] = tab
    summary.append({"ranker": label_,
                    "FullCov@10 (content)": tab.set_index("k").loc[10, "FullCov@k"],
                    "FullCov@20 (content)": tab.set_index("k").loc[20, "FullCov@k"],
                    "Recall@10 (content)": tab.set_index("k").loc[10, "Recall@k"],
                    "FullCov@20 (all gold)": tab_all.set_index("k").loc[20, "FullCov@k"],
                    "median k to cover all content": int(need.median())})
print_df(pd.DataFrame(summary), "coverage by ranker (higher is better; last column: lower is better)")

fig, ax = plt.subplots(figsize=(8.5, 4.8))
style = {"random": ("#B3B3B3", ":"), "bm25_name_q": ("#EF9F27", "--"), "bm25_q": ("#534AB7", "-"),
         "bm25_ev": ("#D4537E", "--"), "bm25_qe": ("#1D9E75", "-")}
for label_, tab in curves.items():
    c, ls = style[label_]
    ax.plot(tab.k, tab["FullCov@k"], ls, marker="o", ms=3, color=c, label=label_)
ax.set_xlabel("k = columns shown to the LLM")
ax.set_ylabel("FullCov@k (content columns)")
ax.set_ylim(0, 1.02)
ax.set_title("Plain BM25 vs random: share of questions with ALL content columns in top-k")
ax.legend()
save_fig(fig, f"06_bm25_as_ranker_{args.tag}")
explain("This is our first real baseline. The trained model (07) must beat the best BM25\n"
        "curve here, otherwise the extra machinery isn't earning its keep.")

# ---------------------------------------------------------------------------
header("6.7  Where BM25 is blind: content columns with ZERO word overlap")
cont = cand[cand.label_graded == 2]
zero = cont[cont.bm25_qe == 0]
console.print(f"content gold columns: {len(cont):,}   with bm25_qe = 0: [bold red]{len(zero):,} "
              f"({len(zero) / len(cont):.0%})[/bold red]")
docs_all = {(db, c.table.lower(), c.name.lower()): column_document(c)
            for db, s in schemas.items() for c in s.columns}
rows = []
for _, r in zero.sample(min(8, len(zero)), random_state=2).iterrows():
    q = labels.loc[r.question_id]
    rows.append({"question": q.question[:60], "evidence": (q.evidence or "")[:40],
                 "missed column": f"{r.table}.{r.column}",
                 "its document": docs_all[(r.db_id, r.table.lower(), r.column.lower())][:45]})
print_df(pd.DataFrame(rows), "examples BM25 cannot see", max_width=60)
explain("Typical reasons: the question mentions a VALUE stored in the column ('Pune', '2019',\n"
        "'POPLATEK PO OBRATU'), uses a synonym, or the column's name is cryptic with no description.\n"
        "Next features: value matching (07) and table context, then the model combines them all.")

# ---------------------------------------------------------------------------
out_path = config.TABLE_DIR / f"feat_bm25_{args.tag}.parquet"
cand[["question_id", "table", "column"] + new_cols].to_parquet(out_path, index=False)
console.print(f"\n[bold green]✅ saved {len(new_cols)} BM25 features → {out_path.relative_to(config.ROOT)}[/bold green]")
