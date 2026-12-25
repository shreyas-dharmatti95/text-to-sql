"""
STEP 8b — Answer-type features: does the question ask for the KIND of thing this column holds?

Error analysis (step 14) found the biggest group of misses were DISPLAY columns: the SQL shows
them in SELECT, but the question never names them.
    "WHO finished second…"            → drivers.forename, drivers.surname   (name-like columns)
    "For the EARLIEST customer…"      → transactions_1k.Date                (date-like column)
    "WHICH school has the HIGHEST…"   → schools.School, satscores.AvgScrMath (name-like / numeric)

So we detect what the QUESTION asks for (its intent) and what KIND of column each one is, and
combine them with how relevant the column's TABLE is (step 08):

    question intent   q_who, q_when, q_count, q_superl, q_agg      (from question words only)
    column kind       col_name_like, col_date_like, col_numeric_type
    combinations      ans_name_tbl   = q_who    × name-like × table relevance (tbl_max_bm25)
                      ans_date_tbl   = q_when   × date-like × table relevance
                      ans_superl_tbl = q_superl × numeric   × table relevance
                      ans_agg_tbl    = q_agg    × numeric   × table relevance
                      ans_count_tbl  = q_count  × primary key × table relevance
                      ans_name_rank  = the table's rank (tbl_rank_bm25) for a name-like column when
                                       the question asks "who/which/name", else 99

Only the QUESTION is used for intent (not the evidence), so these features exist the same way
for real users. They still get a _noev version because they use step 08's table scores.

Run:  python 08b_features_answer.py            (needs steps 03, 04, 07, 08)
      python 08b_features_answer.py --qid 874
Out:  outputs/data/feat_answer_<tag>.parquet
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.panel import Panel

import config
from common import console, explain, header, load_schemas, parse_args, print_df, save_fig, seed_everything
from text_features import tokenize

args = parse_args("Answer-type features",
                  extra=lambda p: p.add_argument("--qid", type=int, default=874, help="question to walk through"))
seed_everything()
keys = ["question_id", "table", "column"]
need = {"candidates": config.TABLE_DIR / f"candidates_{args.split}.parquet",
        "labels": config.TABLE_DIR / f"labels_{args.split}.parquet",
        "table features (08)": config.TABLE_DIR / f"feat_table_{args.tag}.parquet",
        "value features (07)": config.TABLE_DIR / f"feat_values_{args.tag}.parquet"}
for nm, p in need.items():
    if not p.exists():
        console.print(f"[red]Missing {nm}: {p}. Run steps 03, 04, 07 and 08 first"
                      f"{' (with --no-evidence)' if args.no_evidence else ''}.[/red]")
        raise SystemExit(1)
cand = (pd.read_parquet(need["candidates"])
        .merge(pd.read_parquet(need["table features (08)"])[keys + ["tbl_max_bm25", "tbl_rank_bm25"]], on=keys)
        .merge(pd.read_parquet(need["value features (07)"])[keys + ["col_is_numeric"]], on=keys))
labels = pd.read_parquet(need["labels"]).set_index("question_id")
schemas = load_schemas(args.split)

# ---------------------------------------------------------------------------
# 1. What the question asks for (question text only)
# ---------------------------------------------------------------------------
INTENTS = {
    "q_who": r"\b(?:who|whose|whom|name|names|named|list|which|identify|mention|indicate)\b",
    "q_when": r"\b(?:when|date|dates|year|years|month|day|earliest|latest|oldest|youngest|newest|"
              r"recent|recently|first|last|born|birth|birthday|age|older|younger)\b",
    "q_count": r"\b(?:how many|number of|count)\b",
    "q_superl": r"\b(?:highest|lowest|most|least|top|best|worst|max|maximum|min|minimum|largest|"
                r"smallest|biggest|fastest|slowest|longest|shortest|greatest|fewest)\b",
    "q_agg": r"\b(?:average|avg|mean|total|sum|percentage|percent|ratio|rate|difference)\b",
}
intent = pd.DataFrame({k: labels.question.str.lower().str.contains(v, regex=True).astype(int)
                       for k, v in INTENTS.items()})

# ---------------------------------------------------------------------------
# 2. What kind of column it is (schema only)
# ---------------------------------------------------------------------------
NAME_WORDS = {"name", "title", "forename", "surname", "firstname", "lastname", "fullname", "nickname", "label"}
DATE_WORDS = {"date", "dob", "birth", "birthday", "year", "time", "day", "month", "season", "timestamp"}
NUMERIC_TYPES = {"integer", "real", "numeric", "int", "float", "double", "decimal"}
kind = {}
for db, s in schemas.items():
    for c in s.columns:
        words = set(tokenize(f"{c.name} {c.expanded_name}"))
        kind[(db, c.table, c.name)] = (
            int(bool(words & NAME_WORDS)),
            int(c.type.lower() in ("date", "datetime") or bool(words & DATE_WORDS)),
            int(c.type.lower() in NUMERIC_TYPES),
        )
k = np.array([kind[(d, t, c)] for d, t, c in zip(cand.db_id, cand.table, cand.column)])
cand["col_name_like"], cand["col_date_like"], cand["col_numeric_type"] = k[:, 0], k[:, 1], k[:, 2]
cand = cand.join(intent, on="question_id")

# ---------------------------------------------------------------------------
# 3. Combinations with table relevance
# ---------------------------------------------------------------------------
numeric = np.maximum(cand.col_numeric_type, cand.col_is_numeric)
cand["ans_name_tbl"] = cand.q_who * cand.col_name_like * cand.tbl_max_bm25
cand["ans_date_tbl"] = cand.q_when * cand.col_date_like * cand.tbl_max_bm25
cand["ans_superl_tbl"] = cand.q_superl * numeric * cand.tbl_max_bm25
cand["ans_agg_tbl"] = cand.q_agg * numeric * cand.tbl_max_bm25
cand["ans_count_tbl"] = cand.q_count * cand.is_pk * cand.tbl_max_bm25
cand["ans_name_rank"] = np.where(cand.q_who * cand.col_name_like == 1, cand.tbl_rank_bm25, 99)
new_feats = list(INTENTS) + ["col_name_like", "col_date_like", "col_numeric_type",
                             "ans_name_tbl", "ans_date_tbl", "ans_superl_tbl", "ans_agg_tbl",
                             "ans_count_tbl", "ans_name_rank"]

# ---------------------------------------------------------------------------
header("8b.1  What do questions ask for?")
print_df(pd.DataFrame([{"intent": k, "pattern (shortened)": v[:60], "share of questions": f"{intent[k].mean():.0%}",
                        "example": (labels.question[intent[k] == 1].iloc[0][:60] if intent[k].any() else "—")} for k, v in INTENTS.items()]),
         "question intents (from the question words only)", max_width=62)

header("8b.2  What kind of columns are there?")
col_kinds = cand.drop_duplicates(["db_id", "table", "column"])
print_df(pd.DataFrame([{"kind": k, "share of columns": f"{col_kinds[k].mean():.0%}",
                        "examples": ", ".join((col_kinds.table + "." + col_kinds.column)[col_kinds[k] == 1]
                                              .pipe(lambda x: x.sample(min(4, len(x)), random_state=1)))}
                       for k in ["col_name_like", "col_date_like", "col_numeric_type"]]),
         "column kinds (from names and types)", max_width=70)

# ---------------------------------------------------------------------------
header("8b.3  Do the combinations point at the right columns?",
       "Share of rows where the feature fires, by the column's gold role. 'lift' = role rate ÷ unused rate.")
rows = []
for f, role in [("ans_name_tbl", "display"), ("ans_date_tbl", "sort"), ("ans_superl_tbl", "sort"),
                ("ans_agg_tbl", "display"), ("ans_count_tbl", "count")]:
    unused = (cand.loc[cand.label_graded == 0, f] > 0).mean()
    target = (cand.loc[cand.gold_role == role, f] > 0).mean()
    rows.append({"feature": f, "fires on unused": f"{unused:.1%}", f"fires on gold role": f"{target:.1%} ({role})",
                 "lift": f"{target / unused:.1f}×" if unused else "∞"})
print_df(pd.DataFrame(rows), "targeted lift")
fig, ax = plt.subplots(figsize=(9, 4))
roles = ["", "filter", "display", "sort", "group", "join", "count"]
xs = np.arange(len(roles))
for j, (f, c) in enumerate([("ans_name_tbl", "#1D9E75"), ("ans_date_tbl", "#534AB7"), ("ans_superl_tbl", "#D85A30")]):
    ax.bar(xs + (j - 1) * 0.27, [(cand.loc[cand.gold_role == r, f] > 0).mean() * 100 for r in roles],
           width=0.27, color=c, label=f)
ax.set_xticks(xs)
ax.set_xticklabels(["unused"] + roles[1:])
ax.set_ylabel("% of columns where it fires")
ax.set_title("Answer-type features by the column's role in the gold SQL")
ax.legend()
save_fig(fig, f"08b_answer_features_{args.tag}")
explain("ans_name_tbl should fire much more on DISPLAY columns (the 'who/which' answers) than on\n"
        "unused ones; ans_date_tbl and ans_superl_tbl should favour SORT columns (earliest, highest).\n"
        "They're deliberately simple; the model decides how much to trust them.")

# ---------------------------------------------------------------------------
qid = args.qid if args.qid in labels.index else int(labels.index[0])
q = labels.loc[qid]
header(f"8b.4  Walkthrough: question {qid}")
console.print(Panel(f"[bold yellow]Q:[/bold yellow] {q.question}\n[dim]intents: "
                    f"{', '.join(k for k in INTENTS if intent.loc[qid, k])}[/dim]", expand=False))
g = cand[cand.question_id == qid].copy()
g["name"] = g.table + "." + g.column
g["gold"] = g.gold_role.replace("", "-")
show = g[(g.ans_name_tbl > 0) | (g.ans_date_tbl > 0) | (g.label_graded > 0)].sort_values(
    ["ans_name_tbl", "ans_date_tbl"], ascending=False)
print_df(show[["name", "gold", "col_name_like", "col_date_like", "tbl_max_bm25", "tbl_rank_bm25",
               "ans_name_tbl", "ans_date_tbl", "ans_name_rank"]].round(2).head(15),
         "columns the answer-type features light up (plus all gold columns)", highlight_col="label_graded"
         if False else None)
explain("For 'who…' questions, the name-like columns of the most relevant tables get a high\n"
        "ans_name_tbl: exactly the display columns BM25 couldn't see (no word overlap).")

# ---------------------------------------------------------------------------
out = config.TABLE_DIR / f"feat_answer_{args.tag}.parquet"
cand[keys + new_feats].to_parquet(out, index=False)
console.print(f"\n[bold green]✅ saved {len(new_feats)} answer-type features → {out.relative_to(config.ROOT)}[/bold green]")
