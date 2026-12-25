"""
show_question.py — every training row of ONE question, with every column.

Merges the candidate table, folds and all feature files (feat_*_<split>.parquet) for one
question, prints them in the terminal as one panel per column group (so it fits on screen),
and saves the full table as a CSV you can open in Excel / Numbers / VS Code.

Run:  python show_question.py --qid 89
      python show_question.py --qid 895 --rows 20     (only the top 20 rows in the terminal)
Out:  outputs/data/question_<qid>_<split>.csv
"""
import pandas as pd
from rich.panel import Panel

import config
from common import console, header, parse_args, print_df, print_sql


def _extra(p):
    p.add_argument("--qid", type=int, default=89, help="question to show")
    p.add_argument("--rows", type=int, default=100, help="max rows per panel in the terminal")


args = parse_args("Show all rows of one question", extra=_extra)
keys = ["question_id", "table", "column"]

df = pd.read_parquet(config.TABLE_DIR / f"candidates_{args.split}.parquet")
df = df[df.question_id == args.qid]
if df.empty:
    console.print(f"[red]No question {args.qid} in the {args.split} candidates.[/red]")
    raise SystemExit(1)
folds_path = config.TABLE_DIR / f"folds_{args.split}.parquet"
if folds_path.exists():
    df = df.merge(pd.read_parquet(folds_path)[["question_id", "fold"]], on="question_id")
groups = {}
step_order = {"feat_bm25": 0, "feat_values": 1, "feat_table": 2}      # pipeline order: 06, 07, 08
feat_files = sorted(config.TABLE_DIR.glob(f"feat_*_{args.split}.parquet"),
                    key=lambda p: (step_order.get(p.stem.replace(f"_{args.split}", ""), 9), p.name))
for feat_file in feat_files:
    f = pd.read_parquet(feat_file)
    f = f[f.question_id == args.qid]
    groups[feat_file.stem.replace(f"_{args.split}", "")] = [c for c in f.columns if c not in keys]
    df = df.merge(f, on=keys, how="left")

sort_cols = ["label_graded"] + (["bm25_qe"] if "bm25_qe" in df else [])
df = df.sort_values(sort_cols, ascending=False).reset_index(drop=True)
df.insert(0, "row", range(1, len(df) + 1))

q = pd.read_parquet(config.TABLE_DIR / f"labels_{args.split}.parquet").set_index("question_id").loc[args.qid]
header(f"Question {args.qid}: all {len(df)} rows × {df.shape[1] - 1} columns",
       "Sorted: content columns (2) first, then join-only (1), then unused (0); within each by bm25_qe.")
console.print(Panel(f"[bold yellow]Q:[/bold yellow] {q.question}\n[bold cyan]evidence:[/bold cyan] "
                    f"{q.evidence or '(none)'}\n[dim]database: {q.db_id}[/dim]", expand=False))
print_sql(q.SQL)

df["name"] = df.table + "." + df.column
ident = ["row", "name", "type", "is_pk", "is_fk", "label", "label_graded", "table_label"] + \
        (["fold"] if "fold" in df else [])
print_df(df[ident], "identity, key flags and labels", max_rows=args.rows, highlight_col="label")
for g, cols in groups.items():
    # split very wide groups into chunks of 8 feature columns
    for i in range(0, len(cols), 8):
        part = cols[i:i + 8]
        title = f"{g}  ({i + 1}–{i + len(part)} of {len(cols)} features)"
        print_df(df[["row", "name"] + part + ["label_graded"]].round(2), title,
                 max_rows=args.rows, max_width=12, highlight_col="label_graded")

out = config.TABLE_DIR / f"question_{args.qid}_{args.split}.csv"
df.drop(columns=["name"]).round(3).to_csv(out, index=False)
console.print(f"\n[bold green]✅ saved all {len(df)} rows × {df.shape[1] - 2} columns → "
              f"{out.relative_to(config.ROOT)}[/bold green]")
