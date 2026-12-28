"""
STEP 30 — Miss analysis: when the level-1 schema misses a needed column, why?

At k = 15 the final schema (top-15 + FK fill + PKs) contains every gold column for ~89% of questions.
This step looks only at the other ~11% and asks what kind of miss each one is, because each kind has a
different fix:

    near miss          the column ranked just past k (16-30)        → adaptive k per question
    table missing      no column of its table made the schema         → table-level features / stacking
    2nd column         its table is in, but it ranked low there        → within-table features / stacking
    join key           only a join key is missing                      → FK-fill rules
    silent             no word, name or value of it in the question   → semantic matching (cross-encoder, LLM)

The main analysis runs on TRAIN out-of-fold scores (the ranker never saw a question's database when it
scored it), so whatever we design from it is not tuned on dev. --split dev repeats it on dev as a check.

    30.1  how many questions miss, and how many columns each
    30.2  where the missed columns ranked
    30.3  which roles get missed (filter, display, sort, group, count, join)
    30.4  table missing, or column missing inside a table that is there
    30.5  what signal the missed columns had: name, value, any word overlap, nothing
    30.6  which questions miss: difficulty, number of gold columns, database size
    30.7  examples
    30.8  summary: which fix targets how many misses

Run:  python 30_miss_analysis.py                (train, out-of-fold)
      python 30_miss_analysis.py --split dev    (dev, the final model's scores)
Out:  outputs/data/miss_columns_<split>.parquet, figures 30_*_<split>.png
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.panel import Panel

import config
from common import console, explain, header, load_schemas, parse_args, print_df, save_fig, seed_everything
from schema_select import fk_graph, primary_keys, select_schema


def _extra(p):
    p.add_argument("--k", type=int, default=None, help="k of the final schema (default: the k chosen on train)")


args = parse_args("Miss analysis for the level-1 schema", extra=_extra)
if not any(a.startswith("--split") for a in sys.argv[1:]):
    args.split = "train"                                      # default here: train out-of-fold (see docstring)
seed_everything()
SPLIT, SUF = args.split, ("_noev" if args.no_evidence else "")
T = config.TABLE_DIR
res15 = pd.read_csv(T / f"test_results_dev{SUF}.csv")
K = args.k or int(res15[res15.section == "final schema"].set_index("setting").loc["model (TEST), k from train", "k"])
ROLE_ORDER = ["filter", "sort", "group", "display", "count", "join"]
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"

if SPLIT == "train":
    S = pd.read_parquet(T / f"oof_scores_train{SUF}.parquet").rename(columns={"score_lambdarank": "score"})
    what = "train, out-of-fold scores (5 database-grouped folds)"
else:
    S = pd.read_parquet(T / f"test_scores_dev{SUF}.parquet").rename(columns={"score_test": "score"})
    what = "dev, the final model's scores (trained on all of train)"
S = S[["question_id", "db_id", "table", "column", "score"]].copy()
feats = ["bm25_q", "bm25_ev", "bm25_qe", "bm25_name_q", "bm25_name_ev", "val_q_exact", "val_ev_exact", "val_quoted",
         "num_exact", "tbl_name_in_q"]
for f in ("bm25", "values", "table"):
    F = pd.read_parquet(T / f"feat_{f}_{SPLIT}{SUF}.parquet")
    keep = [c for c in feats if c in F.columns and c not in S.columns]
    S = S.merge(F[["question_id", "table", "column"] + keep], on=["question_id", "table", "column"], how="left")
S["key"] = S.table.str.lower() + "." + S.column.str.lower()
S = S.sort_values(["question_id", "score", "table", "column"], ascending=[True, False, True, True])
S["rank"] = S.groupby("question_id").cumcount() + 1
S["rank_in_table"] = S.groupby(["question_id", "table"]).cumcount() + 1
best_in_table = S.groupby(["question_id", "table"])["rank"].transform("min")
S["table_best_rank"] = best_in_table
S["db_cols"] = S.groupby("question_id").key.transform("size")

labels = pd.read_parquet(T / f"labels_{SPLIT}.parquet").set_index("question_id")
labels = labels[labels.index.isin(S.question_id.unique())]
schemas = load_schemas(SPLIT)
graphs = {db: fk_graph(s) for db, s in schemas.items()}
pks = {db: primary_keys(s) for db, s in schemas.items()}

# ---------------------------------------------------------------------------
# One row per (question, gold column): role, rank, in the final schema or not, signals
def role_of(lab) -> dict:
    """Each gold column's main role, by priority (a column that filters and displays counts as filter)."""
    out = {}
    for item in lab.gold_roles:
        col, role = item.rsplit("=", 1)
        if col not in out or ROLE_ORDER.index(role) < ROLE_ORDER.index(out[col]):
            out[col] = role
    return out


idx = S.set_index(["question_id", "key"])
rows, qrows = [], []
for qid, g in S.groupby("question_id", sort=False):
    lab = labels.loc[qid]
    ranked = list(zip(g.table.str.lower(), g.column.str.lower()))
    sel = select_schema(ranked, graphs[lab.db_id], pks[lab.db_id], K)
    kept, kept_tables = sel["columns"], sel["tables"]
    roles = role_of(lab)
    content = set(lab.gold_content_columns)
    gold = list(lab.gold_columns)
    missed = 0
    for col in gold:
        t, c = col.split(".", 1)
        if (qid, col) not in idx.index:                     # gold name not among candidates (rare label noise)
            continue
        r = idx.loc[(qid, col)]
        inside = (t, c) in kept
        missed += not inside
        rows.append({"question_id": qid, "db_id": lab.db_id, "column": col, "role": roles.get(col, "other"),
                     "content": col in content, "in_schema": inside, "table_in_schema": t in kept_tables,
                     "rank": int(r["rank"]), "rank_in_table": int(r.rank_in_table),
                     "table_best_rank": int(r.table_best_rank),
                     **{f: float(r[f]) if f in r and pd.notna(r[f]) else 0.0 for f in feats}})
    qrows.append({"question_id": qid, "db_id": lab.db_id, "difficulty": lab.get("difficulty", ""),
                  "n_gold": len(gold), "n_tables": int(lab.n_gold_tables), "db_cols": int(g.db_cols.iloc[0]),
                  "schema_cols": len(kept), "n_missed": missed, "covered": missed == 0})
C = pd.DataFrame(rows)
Q = pd.DataFrame(qrows)
C["named"] = (C.bm25_name_q > 0) | (C.bm25_name_ev > 0)
C["value_matched"] = (C.val_q_exact > 0) | (C.val_ev_exact > 0) | (C.val_quoted > 0) | (C.num_exact > 0)
C["any_overlap"] = C.bm25_qe > 0
C["silent"] = ~(C.named | C.value_matched | C.any_overlap)
M = C[~C.in_schema].copy()                                   # the missed columns
MQ = Q[~Q.covered]

# ---------------------------------------------------------------------------
header(f"30.1  How many questions miss? ({what}, k = {K})")
console.print(f"final schema covers every gold column for [bold]{Q.covered.mean():.1%}[/bold] of {len(Q):,} questions "
              f"(avg {Q.schema_cols.mean():.1f} columns of {Q.db_cols.mean():.1f}); "
              f"[bold]{len(MQ):,}[/bold] questions miss at least one")
nm = MQ.n_missed.clip(upper=3).map({1: "1", 2: "2", 3: "3+"}).value_counts().reindex(["1", "2", "3+"]).fillna(0)
print_df(pd.DataFrame({"missed columns": nm.index, "questions": nm.values.astype(int),
                       "share of missed questions": (nm.values / len(MQ)).round(3)}), "per missed question")
explain(f"Most missed questions lack ONE column. Rescuing that one column per question is worth up to\n"
        f"{len(MQ) / len(Q):.1%} coverage, about {0.45 * 100 * len(MQ) / len(Q):.1f} EX points at the earlier ~0.45 EX per coverage point.")

# ---------------------------------------------------------------------------
header("30.2  Where did the missed columns rank?")
bins = [K, 20, 25, 30, 50, 100, 10_000]                       # top-k columns are always kept: misses rank > k
names = [f"{K + 1}-20", "21-25", "26-30", "31-50", "51-100", ">100"]
M["rank_bucket"] = pd.cut(M["rank"], bins=bins, labels=names)
rb = M.rank_bucket.value_counts().reindex(names).fillna(0).astype(int)
cum = rb.cumsum() / len(M)
print_df(pd.DataFrame({"rank": names, "missed columns": rb.values, "share": (rb.values / len(M)).round(3),
                       "cumulative": cum.values.round(3)}), f"rank of the {len(M):,} missed columns among all the database's columns")
worst = M.groupby("question_id")["rank"].max()
rescue = pd.DataFrame([{"if k were": k2, "missed questions whose missing columns all rank ≤ k": int((worst <= k2).sum()),
                        "share of missed questions": round(float((worst <= k2).mean()), 3)} for k2 in (20, 25, 30, 40)])
print_df(rescue, "near misses (ignoring that a larger k also adds columns everywhere)")
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(names, rb.values, color=[BLUE] * 3 + [ORANGE] * 3, width=0.7)
for i, v in enumerate(rb.values):
    ax.text(i, v, f"{v / len(M):.0%}", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("missed gold columns")
ax.set_xlabel("rank in the model's ordering")
ax.set_title(f"Where the missed columns ranked ({SPLIT}, k = {K})")
ax.spines[["top", "right"]].set_visible(False)
save_fig(fig, f"30_missed_rank_{SPLIT}")
explain("Blue = near misses (just past k): a per-question k could include them at little cost.\n"
        "Orange = far misses: the ranker really didn't see them; they need better signal, not a bigger k.")

# ---------------------------------------------------------------------------
header("30.3  Which roles get missed?")
by_role = (C.groupby("role").agg(gold_columns=("in_schema", "size"), missed=("in_schema", lambda x: (~x).sum()))
           .reindex([r for r in ROLE_ORDER if r in set(C.role)]).reset_index())
by_role["miss rate"] = (by_role.missed / by_role.gold_columns).round(3)
by_role["share of all misses"] = (by_role.missed / by_role.missed.sum()).round(3)
by_role["median rank when missed"] = [int(M[M.role == r]["rank"].median()) if (M.role == r).any() else "" for r in by_role.role]
print_df(by_role, "gold columns by their role in the SQL")
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(by_role.role[::-1], 100 * by_role["miss rate"][::-1], color=BLUE, height=0.6)
for y, v in enumerate(100 * by_role["miss rate"][::-1]):
    ax.text(v, y, f" {v:.1f}%", va="center", fontsize=9)
ax.set_xlabel("% of gold columns with this role missing from the schema")
ax.set_title(f"Miss rate by role ({SPLIT})")
ax.spines[["top", "right"]].set_visible(False)
save_fig(fig, f"30_miss_by_role_{SPLIT}")
explain("display = SELECTed for the answer, filter = in WHERE, count = only inside COUNT(...).\n"
        "A role with a high miss rate is one the features describe badly.")

# ---------------------------------------------------------------------------
header("30.4  Table missing, or column missing from a table that is there?")
M["kind"] = np.select([~M.table_in_schema, M.role == "join"], ["table not in schema", "join key, table in schema"],
                      "column missing, table in schema")
kinds = M.kind.value_counts().rename_axis("kind").reset_index(name="missed columns")
kinds["share"] = (kinds["missed columns"] / len(M)).round(3)
print_df(kinds, "missed columns")
inside = M[M.kind == "column missing, table in schema"]
if len(inside):
    rt = inside.rank_in_table.clip(upper=6).map(lambda x: str(x) if x < 6 else "6+").value_counts().sort_index()
    print_df(pd.DataFrame({"rank inside its own table": rt.index, "missed columns": rt.values,
                           "share": (rt.values / len(inside)).round(3)}),
             "for columns whose table IS in the schema: how far down their own table they ranked")
    console.print(f"their table's best column ranked (median) [bold]{inside.table_best_rank.median():.0f}[/bold] overall; "
                  f"the missed column itself (median) [bold]{inside['rank'].median():.0f}[/bold]")
fk_cols = {db: {(a, c1) for nb in g.values() for e in nb.values() for (a, c1, b, c2) in e} |
              {(b, c2) for nb in g.values() for e in nb.values() for (a, c1, b, c2) in e} for db, g in graphs.items()}
M["declared_fk"] = [tuple(c.split(".", 1)) in fk_cols[db] for c, db in zip(M.column, M.db_id)]
jk = M[M.role == "join"]
print_df(pd.DataFrame([{"missed join keys": grp, "n": len(d), "declared as FK in the schema": round(float(d.declared_fk.mean()), 3)}
                       for grp, d in (("table in schema", jk[jk.table_in_schema]), ("table not in schema", jk[~jk.table_in_schema]),
                                      ("all", jk)) if len(d)]),
         "can the FK fill even add them? (it only follows declared foreign keys)")
explain("'Table in schema, column missing' with the column 2nd-4th in its table = the model found the right\n"
        "table but scored each column on its own. Features like rank-within-table or 'its table has a top-5\n"
        "column' (stacking) target exactly these. 'Table not in schema' needs table-level signal.\n"
        "Join keys that are NOT declared foreign keys can never be added by the FK fill: BIRD joins on\n"
        "undeclared keys (same-named id columns). Inferring those links would let the fill add them.")

# ---------------------------------------------------------------------------
header("30.5  What signal did the missed columns have?")
sig = pd.DataFrame([{"signal": lab, "covered content columns": round(float(C[C.in_schema & C.content][col].mean()), 3),
                     "missed content columns": round(float(M[M.content][col].mean()), 3)}
                    for lab, col in (("column/table NAME in question or evidence", "named"),
                                     ("a VALUE of it in question or evidence", "value_matched"),
                                     ("any word overlap (BM25 > 0)", "any_overlap"),
                                     ("none of these (silent)", "silent"))])
print_df(sig, "share of content columns (filter / display / sort / group) with each signal")
fig, ax = plt.subplots(figsize=(8, 3.6))
y = np.arange(len(sig))
ax.barh(y + 0.2, 100 * sig["covered content columns"], height=0.4, color=GREY, label="covered")
ax.barh(y - 0.2, 100 * sig["missed content columns"], height=0.4, color=ORANGE, label="missed")
ax.set_yticks(y, ["name", "value", "any overlap", "silent"])
ax.invert_yaxis()
ax.set_xlabel("% of content columns")
ax.set_title(f"Signals: covered vs missed content columns ({SPLIT})")
ax.legend(fontsize=8, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
save_fig(fig, f"30_miss_signals_{SPLIT}")
explain("Silent columns have no lexical link to the question ('richest' → salary). No string feature can\n"
        "find them; that share is the ceiling for semantic models (cross-encoder, LLM linker).")

# ---------------------------------------------------------------------------
header("30.6  Which questions miss?")
parts = []
if Q.difficulty.astype(bool).any() and Q.difficulty.nunique() > 1:
    parts.append(Q.groupby("difficulty").agg(questions=("covered", "size"), miss_rate=("covered", lambda c: 1 - c.mean()))
                 .reset_index().rename(columns={"difficulty": "group"}).assign(by="difficulty"))
Q["gold_bucket"] = pd.cut(Q.n_gold, [0, 2, 4, 6, 100], labels=["1-2", "3-4", "5-6", "7+"])
parts.append(Q.groupby("gold_bucket", observed=True).agg(questions=("covered", "size"),
                                                         miss_rate=("covered", lambda c: 1 - c.mean()))
             .reset_index().rename(columns={"gold_bucket": "group"}).assign(by="gold columns"))
Q["db_bucket"] = pd.cut(Q.db_cols, [0, 30, 60, 100, 10_000], labels=["≤30", "31-60", "61-100", ">100"])
parts.append(Q.groupby("db_bucket", observed=True).agg(questions=("covered", "size"),
                                                       miss_rate=("covered", lambda c: 1 - c.mean()))
             .reset_index().rename(columns={"db_bucket": "group"}).assign(by="database columns"))
grp = pd.concat(parts)[["by", "group", "questions", "miss_rate"]]
grp["miss_rate"] = grp.miss_rate.round(3)
print_df(grp, "miss rate by question type", max_rows=30)
dbs = (Q.groupby("db_id").agg(questions=("covered", "size"), miss_rate=("covered", lambda c: 1 - c.mean()),
                              db_cols=("db_cols", "first")).sort_values("miss_rate", ascending=False).round(3).reset_index())
print_df(dbs.head(8), "databases with the most misses")

# ---------------------------------------------------------------------------
header("30.7  Examples")
show = M.sort_values("rank").groupby("kind").apply(lambda d: d.sample(min(2, len(d)), random_state=config.SEED),
                                                   include_groups=False).reset_index(level=0)
for r in show.itertuples():
    lab = labels.loc[r.question_id]
    top = S[S.question_id == r.question_id].head(8)
    console.print(Panel(f"{lab.question}\n[dim]evidence: {lab.evidence or '—'}[/dim]\n\n"
                        f"missed: [bold red]{r.column}[/bold red] ({r.role}), rank {r.rank}, "
                        f"{r.rank_in_table} in its table; signals: name {r.named}, value {r.value_matched}, "
                        f"overlap {r.any_overlap}\n"
                        f"model's top 8: {', '.join(top.key)}\n[dim]{lab.SQL}[/dim]",
                        title=f"{r.kind}  ·  question {r.question_id} ({lab.db_id})", expand=False))

# ---------------------------------------------------------------------------
header("30.8  Summary: which fix targets how many missed questions")
per_q = M.groupby("question_id").agg(
    near=("rank", lambda x: (x <= 30).all()), table_missing=("table_in_schema", lambda x: (~x).any()),
    join_only=("role", lambda x: (x == "join").all()),
    second_col=("kind", lambda x: (x == "column missing, table in schema").any()),
    silent=("silent", "any"))
fix = pd.DataFrame([
    {"kind of miss": "near miss: every missing column ranks ≤ 30", "fix": "adaptive k per question", "col": "near"},
    {"kind of miss": "a column inside a table that is in the schema", "fix": "within-table / stacking features", "col": "second_col"},
    {"kind of miss": "a whole table is missing", "fix": "table-level features / stacking", "col": "table_missing"},
    {"kind of miss": "only join keys missing", "fix": "infer undeclared FKs for the fill", "col": "join_only"},
    {"kind of miss": "a silent column (no name, value or word overlap)", "fix": "cross-encoder / LLM linker", "col": "silent"}])
fix["missed questions"] = [int(per_q[c].sum()) for c in fix.col]
fix["share of missed"] = (fix["missed questions"] / len(per_q)).round(3)
fix["coverage points if all fixed"] = (100 * fix["missed questions"] / len(Q)).round(1)
print_df(fix.drop(columns="col"), f"{len(per_q):,} missed questions (a question can be in several rows)")
explain("Read the last column as an upper bound per fix: coverage points available if that fix rescued\n"
        "every question of its kind (and broke nothing else). The largest rows are where to work next.")

M.to_parquet(T / f"miss_columns_{SPLIT}{SUF}.parquet", index=False)
console.print(f"\n[bold green]✅ {len(M):,} missed columns → {(T / f'miss_columns_{SPLIT}{SUF}.parquet').relative_to(config.ROOT)}[/bold green]")
