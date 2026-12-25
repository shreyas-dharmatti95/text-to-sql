"""
STEP 8 — Table-context features: judge a column by the company it keeps.

Steps 6–7 score each column on its own. But relevance is partly a TABLE property:
    • a join key like account.district_id shares no words with the question, yet it's needed
      because its table (account) and the table it points to (district) are both needed
    • a column in a table that also contains a strong match is more likely to matter

So for every (question, column) we look at:
    its TABLE        best BM25 / value score among the table's columns (with and without itself)
    its KEY PARTNER  for a foreign key: the table it points to; for a primary key: the tables
                     pointing at it. Are THOSE tables relevant?
    its NEIGHBOURS   tables one foreign-key hop away
    the table NAME   do the table's name words appear in the question?

New feature columns (one row per question × column):
    val_best              one number per column summarising its value matches (step 7)
    tbl_max_bm25          best bm25_qe in this column's table
    tbl_max_other_bm25    best bm25_qe among the OTHER columns of the table
    tbl_max_val           best val_best in the table
    tbl_max_other_val     best val_best among the other columns
    tbl_rank_bm25         rank of the table within the database by tbl_max_bm25 (1 = best)
    tbl_name_in_q         share of the table name's words found in question + evidence
    col_rel_bm25          this column's bm25_qe ÷ tbl_max_bm25 (how it compares to its siblings)
    key_partner_max_bm25  for keys: best tbl_max_bm25 of the table(s) at the other end of the key
    key_partner_max_val   same, for value matches
    key_both_ends_bm25    min(own table's best, partner table's best): high only if BOTH tables
                          the key connects look relevant, i.e. the join is probably needed
    key_both_ends_val     same, for value matches
    tbl_nbr_max_bm25      best tbl_max_bm25 among tables one FK hop away
    tbl_degree            number of tables one FK hop away
    tbl_n_cols            number of columns in the table

Output: outputs/data/feat_table_<split>.parquet   (keyed by question_id, table, column)

Run:  python 08_features_table.py            (needs steps 3, 4, 6, 7)
      python 08_features_table.py --qid 895
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.panel import Panel

import config
from common import (console, evaluate_ranking, explain, header, load_schemas, parse_args,
                    print_df, print_sql, save_fig, seed_everything)
from text_features import tokenize

args = parse_args("Table-context features",
                  extra=lambda p: p.add_argument("--qid", type=int, default=89,
                                                 help="question to walk through"))
seed_everything()

needed = {"candidates": config.TABLE_DIR / f"candidates_{args.split}.parquet",
          "labels": config.TABLE_DIR / f"labels_{args.split}.parquet",
          "BM25 features (06)": config.TABLE_DIR / f"feat_bm25_{args.tag}.parquet",
          "value features (07)": config.TABLE_DIR / f"feat_values_{args.tag}.parquet"}
for name, p in needed.items():
    if not p.exists():
        console.print(f"[red]Missing {name}: {p}. Run steps 3, 4, 6 and 7 first"
                      f"{' (with --no-evidence)' if args.no_evidence else ''}.[/red]")
        raise SystemExit(1)
keys = ["question_id", "table", "column"]
cand = (pd.read_parquet(needed["candidates"])
        .merge(pd.read_parquet(needed["BM25 features (06)"])[keys + ["bm25_qe", "bm25_qe_rank"]], on=keys)
        .merge(pd.read_parquet(needed["value features (07)"]), on=keys))
labels = pd.read_parquet(needed["labels"]).set_index("question_id")
if args.no_evidence:
    labels["evidence"] = ""
    console.print("[yellow]--no-evidence: evidence hints are ignored; reading/writing *_noev files[/yellow]")
schemas = load_schemas(args.split, with_descriptions=False)
qid = args.qid if args.qid in labels.index else int(labels.sample(1, random_state=4).index[0])

# One number per column summarising its value matches: the strongest single piece of evidence.
# (A plain max of step-7 features, each already on a 0–1 scale; no weights are tuned here.)
cand["val_best"] = cand[["val_quoted", "val_ev_exact", "year_in_dates"]].max(axis=1)
cand["val_best"] = np.maximum(cand.val_best, cand.val_q_exact * cand.val_q_spec)
cand["val_best"] = np.maximum(cand.val_best, cand.num_exact * cand.num_spec)


def gold_mark(label: int) -> str:
    return {2: "★ content", 1: "☆ join"}.get(int(label), "")


# ---------------------------------------------------------------------------
header("8.1  The problem: join keys are invisible to word and value matching")
rows = []
for g, nm in [(2, "content (2)"), (1, "join-only (1)")]:
    sub = cand[cand.label_graded == g]
    rows.append({"gold columns": nm, "count": len(sub),
                 "median BM25 rank": f"{sub.bm25_qe_rank.median():.0f}",
                 "in BM25 top 10": f"{(sub.bm25_qe_rank <= 10).mean():.0%}",
                 "BM25 = 0": f"{(sub.bm25_qe == 0).mean():.0%}",
                 "has a value match": f"{(sub.val_best > 0).mean():.0%}"})
print_df(pd.DataFrame(rows), "how well steps 6–7 find each kind of gold column")
explain("Join-only keys (account.district_id, district.district_id...) rarely share words with\n"
        "the question and never contain the question's values. They're needed only because\n"
        "their TABLES are needed. Table context gives them a way to inherit relevance.")

# ---------------------------------------------------------------------------
header("8.2  Table-level aggregates")
g = cand.groupby(["question_id", "table"])


def max_excluding_self(col: str) -> pd.Series:
    """Best value among the OTHER columns of the same table (for each row).

    For every column except the table's single best one, that's the table max (top1).
    For the best column itself, it's the runner-up (top2).
    """
    top1 = g[col].transform("max")
    n_top = cand[col].eq(top1).groupby([cand.question_id, cand.table]).transform("sum")
    ordered = cand[["question_id", "table", col]].sort_values(["question_id", "table", col],
                                                              ascending=[True, True, False])
    second = ordered[ordered.groupby(["question_id", "table"]).cumcount() == 1]
    top2 = cand.set_index(["question_id", "table"]).index.map(
        second.set_index(["question_id", "table"])[col]).fillna(0.0).to_numpy()
    is_unique_top = cand[col].eq(top1) & n_top.eq(1)
    return pd.Series(np.where(is_unique_top, top2, top1), index=cand.index)


cand["tbl_max_bm25"] = g.bm25_qe.transform("max")
cand["tbl_max_other_bm25"] = max_excluding_self("bm25_qe")
cand["tbl_max_val"] = g.val_best.transform("max")
cand["tbl_max_other_val"] = max_excluding_self("val_best")
cand["col_rel_bm25"] = (cand.bm25_qe / cand.tbl_max_bm25.replace(0, np.nan)).fillna(0.0)
cand["tbl_n_cols"] = g.bm25_qe.transform("size")

tables = (cand.groupby(["question_id", "table"])
          .agg(tbl_max_bm25=("bm25_qe", "max"), tbl_max_val=("val_best", "max"),
               table_label=("table_label", "max"), db_id=("db_id", "first")).reset_index())
tables["tbl_rank_bm25"] = tables.groupby("question_id").tbl_max_bm25.rank(ascending=False, method="min")
cand = cand.merge(tables[["question_id", "table", "tbl_rank_bm25"]], on=["question_id", "table"])

# Table name in question?
q_words = {q: set(tokenize(r.question) + tokenize(r.evidence)) for q, r in labels.iterrows()}
name_words = {t: set(tokenize(t)) for t in cand.table.unique()}
cand["tbl_name_in_q"] = [len(name_words[t] & q_words[q]) / max(len(name_words[t]), 1)
                         for q, t in zip(cand.question_id, cand.table)]

ex = labels.loc[qid]
console.print(Panel(f"[bold yellow]Q{qid}:[/bold yellow] {ex.question}\n[bold cyan]evidence:[/bold cyan] "
                    f"{ex.evidence or '(none)'}", expand=False))
print_sql(ex.SQL)
tq = tables[tables.question_id == qid].copy()
best_col = (cand[cand.question_id == qid].sort_values("bm25_qe", ascending=False)
            .groupby("table").column.first())
tq["best column"] = tq.table.map(best_col)
tq["gold table?"] = tq.table_label.map({1: "★", 0: ""})
print_df(tq.sort_values("tbl_rank_bm25")[["tbl_rank_bm25", "table", "best column", "tbl_max_bm25",
                                          "tbl_max_val", "gold table?"]].round(2),
         f"tables of '{ex.db_id}' ranked by their best column", highlight_col="gold table?")
explain("Each table gets the score of its best column. The gold tables usually rise to the top\n"
        "even when some of their needed columns (the join keys) score nothing themselves.")

# ---------------------------------------------------------------------------
header("8.3  Foreign-key partners and neighbours")
# Per database: who points at whom
partners, neighbours = {}, {}
for db_id, s in schemas.items():
    for t1, c1, t2, c2 in s.foreign_keys:
        partners.setdefault((db_id, t1.lower(), c1.lower()), set()).add(t2.lower())   # FK → its target table
        partners.setdefault((db_id, t2.lower(), c2.lower()), set()).add(t1.lower())   # PK ← tables pointing at it
        neighbours.setdefault((db_id, t1.lower()), set()).add(t2.lower())
        neighbours.setdefault((db_id, t2.lower()), set()).add(t1.lower())

tbl_lookup = {(r.question_id, r.table.lower()): (r.tbl_max_bm25, r.tbl_max_val) for r in tables.itertuples()}


def best_of(qid_, tbls, which):
    vals = [tbl_lookup.get((qid_, t), (0.0, 0.0))[which] for t in tbls]
    return max(vals) if vals else 0.0


kp_b, kp_v, nb_b, deg = [], [], [], []
for r in cand.itertuples():
    p = partners.get((r.db_id, r.table.lower(), r.column.lower()), set())
    n = neighbours.get((r.db_id, r.table.lower()), set())
    kp_b.append(best_of(r.question_id, p, 0))
    kp_v.append(best_of(r.question_id, p, 1))
    nb_b.append(best_of(r.question_id, n, 0))
    deg.append(len(n))
cand["key_partner_max_bm25"], cand["key_partner_max_val"] = kp_b, kp_v
cand["tbl_nbr_max_bm25"], cand["tbl_degree"] = nb_b, deg
cand["key_both_ends_bm25"] = np.minimum(cand.tbl_max_bm25, cand.key_partner_max_bm25)
cand["key_both_ends_val"] = np.minimum(cand.tbl_max_val, cand.key_partner_max_val)

show_cols = ["table", "column", "label_graded", "bm25_qe", "bm25_qe_rank", "tbl_max_bm25",
             "key_partner_max_bm25", "key_both_ends_bm25"]
exq = cand[cand.question_id == qid]
key_rows = exq[(exq.is_pk == 1) | (exq.is_fk == 1)].sort_values(["label_graded", "key_both_ends_bm25"],
                                                               ascending=False)
print_df(key_rows[show_cols].round(2).head(10), f"key columns of question {qid}: old view (bm25) vs new features",
         highlight_col="label_graded")
explain("Green join keys: BM25 gave them little or nothing. Their PARTNER table looks relevant,\n"
        "but so does the partner of disp/loan/order.account_id: they all point at 'account', a hub.\n"
        "key_both_ends_bm25 = min(own table, partner table) separates them: a join is only needed\n"
        "when BOTH tables it connects are needed (disp, loan, order themselves score low).")

# ---------------------------------------------------------------------------
header("8.4  Does table context help find JOIN keys?",
       "Among key columns only (PK or FK), rank by a score; are the gold keys at the top?")
keys_only = cand[(cand.is_pk == 1) | (cand.is_fk == 1)].copy()
keys_only["score_random"] = 0.0

ks = [1, 2, 3, 4, 6, 8, 10, 15]
res, curves = [], {}
for nm, col in [("random", "score_random"), ("bm25_qe (its own words)", "bm25_qe"),
                ("tbl_max_bm25 (its table)", "tbl_max_bm25"),
                ("key_partner_max_bm25 (other end)", "key_partner_max_bm25"),
                ("key_both_ends_bm25 (both tables)", "key_both_ends_bm25")]:
    tab, need = evaluate_ranking(keys_only, col, ks, gold="any", seed=config.SEED)
    curves[nm] = tab
    t = tab.set_index("k")
    res.append({"score": nm, "FullCov@2": t.loc[2, "FullCov@k"], "FullCov@4": t.loc[4, "FullCov@k"],
                "FullCov@6": t.loc[6, "FullCov@k"], "median k": int(need.median()) if need.notna().any() else None})
print_df(pd.DataFrame(res), f"covering ALL gold key columns (≈{keys_only.groupby('question_id').size().median():.0f} "
                            f"key columns per question)")
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for (nm, tab), c in zip(curves.items(), ["#B3B3B3", "#534AB7", "#EF9F27", "#D4537E", "#1D9E75"]):
    ax.plot(tab.k, tab["FullCov@k"], "-o", ms=3, color=c, label=nm)
ax.set_xlabel("k = key columns kept")
ax.set_ylabel("FullCov@k (all gold keys)")
ax.set_ylim(0, 1.02)
ax.set_title("Finding the needed join keys: own words vs table context")
ax.legend(fontsize=8)
save_fig(fig, f"08_join_keys_{args.tag}")
explain("A key's own words are a poor guide; its table and its partner table are much better.\n"
        "This is the signal the model gets from table context. (Later, the foreign-key fill step\n"
        "will also add join keys deterministically once the right tables are chosen.)")

# ---------------------------------------------------------------------------
header("8.5  Picking the right TABLES",
       "Rank each question's tables; TableCov@k = all gold tables within the top-k tables.")
tables["score_random"] = 0.0
tables["label_graded"] = tables.table_label * 2          # reuse evaluate_ranking: gold table = 2
tables["score_bm25_then_val"] = tables.tbl_max_bm25 + 100 * (tables.tbl_max_val >= 0.5)
tks = [1, 2, 3, 4, 5, 6]
res = []
for nm, col in [("random", "score_random"), ("best column BM25", "tbl_max_bm25"),
                ("strong value match first, then BM25", "score_bm25_then_val")]:
    tab, need = evaluate_ranking(tables, col, tks, gold="content", seed=config.SEED)
    t = tab.set_index("k")
    res.append({"table ranking": nm, **{f"TableCov@{k}": t.loc[k, "FullCov@k"] for k in (1, 2, 3, 4)},
                "median tables needed": int(need.median())})
print_df(pd.DataFrame(res), f"covering ALL gold tables (median {tables.groupby('question_id').size().median():.0f} "
                            f"tables per database, {tables.groupby('question_id').table_label.sum().mean():.1f} needed)")
explain("Picking tables is easier than picking columns: far fewer candidates. Once the right\n"
        "tables are known, the join keys between them follow from the foreign-key graph.")

# ---------------------------------------------------------------------------
header("8.6  Do the new features separate the classes?")
new_feats = ["val_best", "tbl_max_bm25", "tbl_max_other_bm25", "tbl_max_val", "tbl_max_other_val",
             "tbl_rank_bm25", "tbl_name_in_q", "col_rel_bm25", "key_partner_max_bm25",
             "key_partner_max_val", "key_both_ends_bm25", "key_both_ends_val",
             "tbl_nbr_max_bm25", "tbl_degree", "tbl_n_cols"]
summ = cand.groupby("label_graded")[new_feats].mean().T.round(2)
summ.columns = ["unused (0)", "join-only (1)", "content (2)"]
print_df(summ.reset_index().rename(columns={"index": "feature"}), "mean feature value by label")
explain("Most table features are higher for BOTH kinds of gold column, which is the point:\n"
        "they lift join keys that steps 6–7 couldn't see. tbl_rank_bm25 should be LOWER\n"
        "(better) for gold columns. Degree and #columns are context the model may or may not use.")

# ---------------------------------------------------------------------------
header("8.7  All features so far: how related are they?")
all_feats = pd.read_parquet(needed["BM25 features (06)"]).merge(
    pd.read_parquet(needed["value features (07)"]), on=keys).merge(cand[keys + new_feats], on=keys)
fcols = [c for c in all_feats.columns if c not in keys]
corr = all_feats[fcols].corr(method="spearman").fillna(0)
fig, ax = plt.subplots(figsize=(11, 9.5))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(fcols)))
ax.set_yticks(range(len(fcols)))
ax.set_xticklabels(fcols, rotation=90, fontsize=7)
ax.set_yticklabels(fcols, fontsize=7)
for b in (13, 13 + 14):
    ax.axhline(b - 0.5, color="black", lw=0.8)
    ax.axvline(b - 0.5, color="black", lw=0.8)
ax.set_title("Spearman correlation of all features (blocks: BM25 | values | table context)")
fig.colorbar(im, ax=ax, shrink=0.7)
save_fig(fig, f"08_feature_correlation_{args.tag}")
console.print(f"total features: [bold]{len(fcols)}[/bold]  (BM25 13 + values 14 + table context {len(new_feats)})")
explain("Strongly correlated features (dark red blocks) carry overlapping information, e.g.\n"
        "bm25_q / bm25_qe / their ranks. Gradient-boosted trees cope with this fine, and the\n"
        "ablations after training will tell us which groups actually matter.")

# ---------------------------------------------------------------------------
out_path = config.TABLE_DIR / f"feat_table_{args.tag}.parquet"
cand[keys + new_feats].to_parquet(out_path, index=False)
console.print(f"\n[bold green]✅ saved {len(new_feats)} table-context features → "
              f"{out_path.relative_to(config.ROOT)}[/bold green]")
