"""
STEP 4 — Build the candidate table: the exact shape a ranking model trains on.

For every question, list EVERY column of its database as a candidate:

    question_id | db_id | table | column | type | is_pk | is_fk | label | label_graded
    ------------+-------+-------+--------+------+-------+-------+-------+-------------
        17      | ipl   | match | season | INT  |   0   |   0   |   1   |     2     <- content column
        17      | ipl   | match | id     | INT  |   1   |   0   |   1   |     1     <- join-only key
        17      | ipl   | match | winner | TEXT |   0   |   0   |   0   |     0     <- not needed
        ...

label        : 1 if the gold SQL uses the column at all (binary)
label_graded : 2 = content column, 1 = join-only / COUNT(col)-only, 0 = not used  (what LambdaRank trains on)
gold_role    : where the gold SQL uses it: filter / display / sort / group / join / count ('' if unused)

All rows with the same question_id form one GROUP. The ranker's job: put content
columns at the top of each group. Features get added by the 06+ scripts; this file
only builds the skeleton + labels, and measures a RANDOM ranker as the floor.

Run:  python 04_build_candidates.py        (needs step 3 first)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from common import (console, evaluate_ranking, explain, header, load_schemas, parse_args,
                    print_df, save_fig, seed_everything)

args = parse_args("Build the (question, column) candidate table")
seed_everything()

labels_path = config.TABLE_DIR / f"labels_{args.split}.parquet"
if not labels_path.exists():
    console.print(f"[red]Missing {labels_path}. Run 03_extract_labels.py first.[/red]")
    raise SystemExit(1)
labels = pd.read_parquet(labels_path)
if "gold_roles" not in labels:
    console.print("[red]labels file is from an older 03. Re-run 03_extract_labels.py first.[/red]")
    raise SystemExit(1)
schemas = load_schemas(args.split, with_descriptions=False)

# ---------------------------------------------------------------------------
header("4.1  Expanding questions × columns")
rows = []
for _, q in labels.iterrows():
    gold_cols = set(q.gold_columns)
    content_cols = set(q.gold_content_columns)
    gold_tables = set(q.gold_tables)
    role_of = dict(r.split("=", 1) for r in q.gold_roles)
    for c in schemas[q.db_id].columns:
        key = f"{c.table.lower()}.{c.name.lower()}"
        rows.append({
            "question_id": q.question_id,
            "db_id": q.db_id,
            "table": c.table,
            "column": c.name,
            "type": c.type,
            "is_pk": int(c.is_pk),
            "is_fk": int(c.fk_to is not None),
            "label": int(key in gold_cols),                                     # used at all?
            "label_graded": 2 if key in content_cols else (1 if key in gold_cols else 0),
            "table_label": int(c.table.lower() in gold_tables),                 # its table needed?
            "gold_role": role_of.get(key, ""),
        })
cand = pd.DataFrame(rows)

console.print(f"questions                 : {labels.question_id.nunique():,}")
console.print(f"candidate rows            : [bold]{len(cand):,}[/bold]  (= Σ over questions of #columns in its DB)")
grades = cand.label_graded.value_counts().sort_index(ascending=False)
print_df(pd.DataFrame({
    "label_graded": grades.index,
    "meaning": [{2: "content column", 1: "join-only or COUNT(col)-only", 0: "not used"}[g] for g in grades.index],
    "rows": grades.values,
    "share": [f"{v / len(cand):.2%}" for v in grades.values],
}), "graded labels")
console.print(f"rows whose TABLE is needed: {cand.table_label.mean():.2%}")

# ---------------------------------------------------------------------------
ex_id = labels.sample(1, random_state=11).question_id.iloc[0]
ex_q = labels.set_index("question_id").loc[ex_id]
group = cand[cand.question_id == ex_id]
header(f"4.2  One group = one question ({len(group)} candidate columns)",
       "Green rows are used by the gold SQL (label_graded 2 = content, 1 = join-only).")
console.print(f"[bold yellow]Q:[/bold yellow] {ex_q.question}")
console.print(f"[bold cyan]evidence:[/bold cyan] {ex_q.evidence or '(none)'}\n")
print_df(group.drop(columns=["question_id"]), f"candidates for question {ex_id}",
         max_rows=60, highlight_col="label")

# ---------------------------------------------------------------------------
header("4.3  Group sizes and class balance")
gstats = cand.groupby("question_id").agg(group_size=("label", "size"),
                                         content=("label_graded", lambda s: (s == 2).sum()),
                                         join_only=("label_graded", lambda s: (s == 1).sum()))
print_df(gstats.describe().round(1).reset_index(), "per-question group statistics")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(gstats.group_size, bins=30, color="#534AB7")
axes[0].set_title("candidates per question (group size)")
axes[0].set_xlabel("columns in the question's database")
per_db = cand.groupby("db_id").label.mean().sort_values() * 100
axes[1].barh(per_db.index, per_db.values, color="#D85A30")
axes[1].set_title("% positive candidates, by database")
axes[1].set_xlabel("% of candidate rows with label = 1")
save_fig(fig, f"04_groups_and_balance_{args.split}")
explain("LambdaRank (our model later) learns WITHIN each group: it only compares columns\n"
        "of the same question. We pass group sizes to LightGBM so it knows where groups start and end.")

# ---------------------------------------------------------------------------
header("4.4  The floor: how good is a RANDOM ranking?",
       "Every column gets the same score, ties broken randomly = a random ranking.")
ks = [1, 3, 5, 10, 15, 20, 30, 40, 60, 80, 100]
cand["score_random"] = 0.0
tab_any, need_any = evaluate_ranking(cand, "score_random", ks, gold="any", seed=config.SEED)
tab_con, need_con = evaluate_ranking(cand, "score_random", ks, gold="content", seed=config.SEED)
both = tab_any.rename(columns={"FullCov@k": "FullCov@k (all gold)", "Recall@k": "Recall@k (all gold)"}).merge(
    tab_con[["k", "FullCov@k", "Recall@k"]].rename(
        columns={"FullCov@k": "FullCov@k (content only)", "Recall@k": "Recall@k (content only)"}), on="k")
print_df(both, "random ranker")
console.print(f"columns a random ranking must show to cover ALL gold columns: "
              f"median [bold]{need_any.median():.0f}[/bold]   "
              f"(content only: median [bold]{need_con.median():.0f}[/bold])")

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(both.k, both["FullCov@k (all gold)"], "o-", color="#D85A30", label="FullCov@k, all gold")
ax.plot(both.k, both["FullCov@k (content only)"], "o--", color="#1D9E75", label="FullCov@k, content only")
ax.plot(both.k, both["Recall@k (all gold)"], "s:", color="#534AB7", label="Recall@k, all gold")
ax.axhline(1.0, color="#888", ls=":", lw=1)
ax.set_xlabel("k = columns shown to the LLM")
ax.set_ylabel("score")
ax.set_ylim(0, 1.05)
ax.set_title("No-skill baseline: the curve our features and ranker must beat")
ax.legend()
save_fig(fig, f"04_random_baseline_{args.split}")
explain("FullCov@k is strict: a question only counts if ALL its gold columns are in the top-k.\n"
        "'content only' ignores join keys, since the foreign-key fill adds those afterwards.\n"
        "A good ranker pushes the curves up and to the LEFT: near-perfect coverage with few columns.")

# ---------------------------------------------------------------------------
out_path = config.TABLE_DIR / f"candidates_{args.split}.parquet"
cand.drop(columns=["score_random"]).to_parquet(out_path, index=False)
console.print(f"\n[bold green]✅ saved candidates → {out_path.relative_to(config.ROOT)}[/bold green]")
