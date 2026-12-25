"""
STEP 1 — Explore the questions.

What we're looking at: each BIRD example is
    question  (plain English)  +  evidence (a hint)  +  gold SQL  +  which database it's about

Run:  python 01_explore_questions.py            (uses dev by default)
      python 01_explore_questions.py --split train
"""
import matplotlib.pyplot as plt
import pandas as pd
from rich.panel import Panel

from common import (console, explain, header, load_questions, parse_args, print_df,
                    print_sql, save_fig, seed_everything)

args = parse_args("Explore BIRD questions")
seed_everything()
df = load_questions(args.split)

# ---------------------------------------------------------------------------
header("1.1  How big is this split?")
console.print(f"questions : [bold]{len(df):,}[/bold]")
console.print(f"databases : [bold]{df.db_id.nunique()}[/bold]")
console.print(f"with an evidence hint : [bold]{(df.evidence.str.len() > 0).mean():.0%}[/bold]")
console.print(f"fields per example : {list(df.columns)}\n")

# ---------------------------------------------------------------------------
header("1.2  A few real examples", "Read these slowly: this is exactly what the system receives.")
for _, r in df.sample(3, random_state=1).iterrows():
    console.print(Panel(
        f"[bold]database:[/bold] {r.db_id}    [bold]difficulty:[/bold] {r.difficulty}\n\n"
        f"[bold yellow]question:[/bold yellow] {r.question}\n"
        f"[bold cyan]evidence:[/bold cyan] {r.evidence or '(none)'}",
        title=f"question_id {r.question_id}", expand=False))
    print_sql(r.SQL)
explain("The question is what a user types. The evidence is extra domain knowledge\n"
        "(e.g. 'eligible free rate = Free Meal Count / Enrollment'). The gold SQL is the\n"
        "correct answer: we'll mine it for LABELS (which columns are actually needed).")

# ---------------------------------------------------------------------------
header("1.3  Questions per database")
per_db = df.db_id.value_counts().rename_axis("db_id").reset_index(name="n_questions")
print_df(per_db, "questions per database", max_rows=30)

fig, ax = plt.subplots(figsize=(10, 4))
ax.barh(per_db.db_id[::-1], per_db.n_questions[::-1], color="#534AB7")
ax.set_xlabel("number of questions")
ax.set_title(f"BIRD {args.split}: questions per database")
save_fig(fig, f"01_questions_per_db_{args.split}")
explain("Questions are NOT evenly spread. When we split data later, we split by DATABASE,\n"
        "so a big database landing in the test fold changes the test size a lot.")

# ---------------------------------------------------------------------------
header("1.4  How complex is the SQL?")
df["sql_tokens"] = df.SQL.str.split().str.len()
df["n_joins"] = df.SQL.str.upper().str.count(r"\bJOIN\b")
df["has_subquery"] = df.SQL.str.upper().str.count(r"\bSELECT\b") > 1
df["n_tables_mentioned"] = df.n_joins + 1

summary = df.groupby("difficulty").agg(
    n=("question_id", "size"),
    avg_sql_tokens=("sql_tokens", "mean"),
    avg_joins=("n_joins", "mean"),
    pct_subquery=("has_subquery", "mean"),
).round(2).reset_index()
print_df(summary, "SQL complexity by difficulty")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].hist(df.sql_tokens, bins=40, color="#1D9E75")
axes[0].set_title("SQL length (tokens)")
axes[1].bar(*zip(*sorted(df.n_joins.value_counts().items())), color="#1D9E75")
axes[1].set_title("number of JOINs per query")
axes[1].set_xlabel("joins")
if df.difficulty.nunique() > 1:
    df.difficulty.value_counts().plot.bar(ax=axes[2], color="#1D9E75")
    axes[2].set_title("difficulty labels")
else:
    axes[2].axis("off")
save_fig(fig, f"01_sql_complexity_{args.split}")
explain("Most queries touch 1–3 tables. A query with 2 JOINs needs 3 tables, and missing\n"
        "any one of them makes the question impossible: that's why table/column ranking matters.")

# ---------------------------------------------------------------------------
header("1.5  Keywords that hint at the SQL shape")
patterns = {
    "how many / number of → COUNT": r"\bhow many\b|\bnumber of\b",
    "average / mean → AVG": r"\baverage\b|\bmean\b",
    "highest / most / top → ORDER BY … DESC": r"\bhighest\b|\bmost\b|\btop\b|\bmaximum\b",
    "percentage / ratio → division": r"\bpercent|\bratio\b|\brate\b",
    "lowest / least / bottom → ORDER BY … ASC": r"\blowest\b|\bleast\b|\bbottom\b|\bminimum\b"
}
rows = [{"pattern": k, "share of questions": f"{df.question.str.lower().str.contains(v).mean():.0%}"}
        for k, v in patterns.items()]
print_df(pd.DataFrame(rows), "question wording")
explain("These cue words become features later (e.g. 'how many' + a primary key column\n"
        "→ that key is probably needed for COUNT).")
