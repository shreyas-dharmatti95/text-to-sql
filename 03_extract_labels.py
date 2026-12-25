"""
STEP 3 — Turn gold SQL into LABELS.

The ranker needs to know, for each question, which columns are "relevant".
Nobody labelled that by hand, but the gold SQL tells us: any column the
correct query touches is relevant. We parse the SQL with sqlglot and resolve:

    • aliases        T1.name  → which table is T1?
    • bare columns   name     → which table in FROM has a column called 'name'?
    • subqueries     each SELECT has its own aliases, resolved separately
    • odd names      `Free Meal Count (K-12)` (spaces, brackets, any case)

Each gold column also gets a ROLE (from where it appears in the SQL):
    • filter  : WHERE / HAVING                     (e.g. WHERE A3 = 'east Bohemia')
    • sort    : ORDER BY                           (e.g. ORDER BY dob DESC)
    • group   : GROUP BY
    • display : only in the SELECT list            (e.g. SELECT forename, surname)
    • join    : only inside JOIN ... ON            (plumbing that connects tables)
    • count   : only as a bare COUNT(col)          (incidental: COUNT(*) would do the same)
A column used in several places gets the most meaningful one (filter > sort > group > display).
Graded labels: content (filter/sort/group/display) = 2, join-only or count-only = 1, unused = 0.

Output: outputs/data/labels_<split>.parquet
        one row per question with its gold tables and gold columns (+ content / join-only split).

Run:  python 03_extract_labels.py
      python 03_extract_labels.py --show 8        (walk through 8 examples)
"""
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import sqlglot
from rich.panel import Panel
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

import config
from common import (Schema, console, explain, header, load_questions, load_schemas, parse_args,
                    print_df, print_schema, print_sql, save_fig, seed_everything)

args = parse_args("Extract gold tables/columns from BIRD SQL",
                  extra=lambda p: p.add_argument("--show", type=int, default=4,
                                                 help="how many worked examples to print"))
seed_everything()


# ---------------------------------------------------------------------------
# The extractor
# ---------------------------------------------------------------------------
def extract_gold(sql: str, schema: Schema) -> dict:
    """
    Returns {
      'tables':   set of lower-cased table names used,
      'columns':  set of (table, column) lower-cased pairs used,
      'content':  the subset used for meaning (not only in JOIN ... ON, not only as COUNT(col)),
      'roles':    {(table, column): final role}  (filter / sort / group / display / join / count),
      'trace':    list of (what we saw in the SQL, how we resolved it)   <- for printing
      'unresolved': list of column names we couldn't place,
      'status':   'ok' | 'ambiguous' | 'parse_error'
    }
    """
    # Lookup tables built from the schema (everything lower-cased)
    table_cols = {t.lower(): {c.name.lower() for c in schema.columns_of(t)} for t in schema.tables}
    out = {"tables": set(), "columns": set(), "content": set(), "roles": {}, "trace": [],
           "unresolved": [], "status": "ok"}
    seen_roles: dict = {}

    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception as e:                                         # noqa: BLE001
        out["status"] = "parse_error"
        out["trace"].append((sql[:60], f"PARSE ERROR: {e}", "-"))
        return out

    # 1) Tables: every real table that appears anywhere in the query (covers COUNT(*) too)
    for t in tree.find_all(exp.Table):
        if t.name.lower() in table_cols:
            out["tables"].add(t.name.lower())

    # A global alias map, used as a fallback for correlated subqueries
    global_alias = {}
    for t in tree.find_all(exp.Table):
        global_alias[(t.alias or t.name).lower()] = t.name.lower()

    def add(table: str, col: str, seen: str, how: str, role: str):
        out["columns"].add((table, col))
        out["tables"].add(table)
        seen_roles.setdefault((table, col), set()).add(role)
        out["trace"].append((seen, f"{how} → {table}.{col}", role))

    # 2) Columns: walk each SELECT scope so aliases are resolved in the right place
    try:
        scopes = list(traverse_scope(tree))
    except Exception:                                              # noqa: BLE001
        scopes = []

    if scopes:
        # sqlglot also lists a subquery's bare columns under the OUTER scope (they might be
        # correlated). traverse_scope yields innermost scopes first, so resolving each column
        # node only once means it is resolved in its own SELECT, against its own FROM.
        # Without this, `(SELECT COUNT(Id) FROM users)` inside a users⋈badges query
        # was wrongly labelled badges.id too.
        done = set()
        for scope in scopes:
            # alias -> real table, for tables directly in this scope's FROM/JOIN
            local = {a.lower(): src.name.lower() for a, src in scope.sources.items()
                     if isinstance(src, exp.Table) and src.name.lower() in table_cols}
            for col in scope.columns:
                if id(col) in done:
                    continue
                done.add(id(col))
                _resolve(col, local, global_alias, table_cols, add, out)
    else:                                                           # fallback: whole query at once
        for col in tree.find_all(exp.Column):
            _resolve(col, global_alias, global_alias, table_cols, add, out)

    # One role per column: the most meaningful place it appears
    for key, rs in seen_roles.items():
        role = next((r for r in ROLE_PRIORITY if r in rs), "other")
        out["roles"][key] = role
        if role not in ("join", "count"):
            out["content"].add(key)

    # Keep only tables the schema knows about
    out["tables"] &= set(table_cols)
    return out


# filter > sort > group > display > other > count > join
ROLE_PRIORITY = ["filter", "sort", "group", "display", "other", "count", "join"]


def column_role(col) -> str:
    """Where this ONE occurrence of a column sits in the SQL.

    • bare argument of COUNT(col) (no DISTINCT)  → 'count'   (COUNT(*) would do the same)
    • otherwise climb the syntax tree to the nearest clause:
        JOIN ... ON → 'join',  WHERE / HAVING → 'filter',  ORDER BY → 'sort',
        GROUP BY → 'group',    the SELECT list → 'display'
    """
    if isinstance(col.parent, exp.Count) and not isinstance(col.parent.this, exp.Distinct):
        return "count"
    node = col
    while node.parent is not None:
        p = node.parent
        if isinstance(p, exp.Join) and node.arg_key == "on":
            return "join"
        if isinstance(p, (exp.Where, exp.Having)):
            return "filter"
        if isinstance(p, exp.Order):
            return "sort"
        if isinstance(p, exp.Group):
            return "group"
        if isinstance(p, exp.Select) and node.arg_key == "expressions":
            return "display"
        node = p
    return "other"


def _resolve(col, local, global_alias, table_cols, add, out):
    name = col.name.lower()
    role = column_role(col)
    qualifier = (col.table or "").lower()
    seen = f"{col.table + '.' if col.table else ''}{col.name}"

    if qualifier:                                   # e.g. T1.County
        table = local.get(qualifier) or global_alias.get(qualifier)
        if table and name in table_cols.get(table, set()):
            add(table, name, seen, f"alias {col.table}", role)
        else:
            out["unresolved"].append(seen)
        return

    # Bare column, e.g. County: which table in this SELECT has it?
    candidates = sorted({t for t in local.values() if name in table_cols[t]})
    if not candidates:   # maybe it's in an outer query (correlated subquery)
        candidates = sorted({t for t in global_alias.values() if name in table_cols.get(t, set())})
    if len(candidates) == 1:
        add(candidates[0], name, seen, "only table with this column", role)
    elif len(candidates) > 1:
        for t in candidates:                       # genuinely ambiguous: keep all, flag it
            add(t, name, seen, "AMBIGUOUS, kept", role)
        out["status"] = "ambiguous"
    else:
        # Not a column at all: a SELECT alias (ORDER BY total) or a "string" in double quotes
        out["unresolved"].append(seen)


# ---------------------------------------------------------------------------
# Run it on every question
# ---------------------------------------------------------------------------
questions = load_questions(args.split)
schemas = load_schemas(args.split)

results = []
for _, q in questions.iterrows():
    g = extract_gold(q.SQL, schemas[q.db_id])
    results.append({**q.to_dict(),
                    "gold_tables": sorted(g["tables"]),
                    "gold_columns": sorted(f"{t}.{c}" for t, c in g["columns"]),
                    "gold_content_columns": sorted(f"{t}.{c}" for t, c in g["content"]),
                    "gold_join_columns": sorted(f"{t}.{c}" for t, c in g["columns"] - g["content"]),
                    "gold_count_only_columns": sorted(f"{t}.{c}" for (t, c), r in g["roles"].items()
                                                      if r == "count"),
                    "gold_roles": sorted(f"{t}.{c}={r}" for (t, c), r in g["roles"].items()),
                    "n_gold_tables": len(g["tables"]),
                    "n_gold_columns": len(g["columns"]),
                    "n_content_columns": len(g["content"]),
                    "n_db_columns": len(schemas[q.db_id].columns),
                    "unresolved": g["unresolved"],
                    "status": g["status"],
                    "_trace": g["trace"]})
labels = pd.DataFrame(results)
labels["pct_of_db_needed"] = labels.n_gold_columns / labels.n_db_columns

# ---------------------------------------------------------------------------
header("3.1  Worked examples: SQL in, labels out",
       "Follow each line of the trace: what sqlglot saw → how we resolved it.")
for _, r in labels.sample(min(args.show, len(labels)), random_state=7).iterrows():
    console.print(Panel(f"[bold yellow]{r.question}[/bold yellow]\n[dim]db: {r.db_id}[/dim]",
                        expand=False))
    print_sql(r.SQL)
    trace = pd.DataFrame(r._trace, columns=["seen in SQL", "resolved as", "role"]).drop_duplicates()
    print_df(trace, "resolution trace")
    console.print(f"[bold green]gold tables :[/bold green] {r.gold_tables}")
    console.print(f"[bold green]gold columns:[/bold green] {r.gold_columns}")
    console.print(f"   [green]content (label 2):[/green] {list(r.gold_content_columns)}")
    console.print(f"   [yellow]join-only (label 1):[/yellow] {list(r.gold_join_columns)}")
    if r.unresolved:
        console.print(f"[dim]ignored (aliases/strings, not columns): {r.unresolved}[/dim]")
    console.print()

# One example shown on the full schema, so you see the needle in the haystack
ex = labels.sample(1, random_state=3).iloc[0]
header(f"3.2  The needle in the haystack: question {ex.question_id} on '{ex.db_id}'",
       f"{ex.n_gold_columns} green columns out of {ex.n_db_columns}. The ranker must find the green ones.")
console.print(f"[bold yellow]{ex.question}[/bold yellow]\n")
gold_keys = {tuple(s.split(".", 1)) for s in ex.gold_columns}
print_schema(schemas[ex.db_id], highlight=gold_keys, show_descriptions=False)

# ---------------------------------------------------------------------------
header("3.3  Did the parser work? (check this before trusting any model)")
status = labels.status.value_counts().rename_axis("status").reset_index(name="questions")
print_df(status, "extraction status")
no_cols = labels[labels.n_gold_columns == 0]
console.print(f"questions with ZERO gold columns: [bold]{len(no_cols)}[/bold] "
              f"(usually pure COUNT(*) queries — fine, the table is still labelled)")
unres = Counter(u for lst in labels.unresolved for u in lst).most_common(10)
print_df(pd.DataFrame(unres, columns=["unresolved name", "times"]),
         "most common unresolved names (should be aliases / string literals, not real columns)")
explain("'ambiguous' means a bare column name exists in two joined tables, so we kept both.\n"
        "Hand-check ~50 examples (python 03_extract_labels.py --show 50). A buggy label\n"
        "extractor silently caps how good the ranker can ever get.")

# ---------------------------------------------------------------------------
header("3.4  How many columns does a question need?")
desc = labels[["n_gold_tables", "n_gold_columns", "n_db_columns", "pct_of_db_needed"]].describe()
print_df(desc.round(3).reset_index(), "distribution")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].bar(*zip(*sorted(labels.n_gold_tables.value_counts().items())), color="#534AB7")
axes[0].set_title("gold TABLES per question")
axes[0].set_xticks(sorted(labels.n_gold_tables.unique()))
axes[1].hist(labels.n_gold_columns, bins=range(0, labels.n_gold_columns.max() + 2), color="#534AB7")
axes[1].set_title("gold COLUMNS per question")
axes[2].hist(labels.pct_of_db_needed * 100, bins=30, color="#D85A30")
axes[2].set_title("% of the database's columns that are needed")
axes[2].set_xlabel("%")
save_fig(fig, f"03_label_distribution_{args.split}")
explain("Typically only a few % of a database's columns are needed: a heavily imbalanced\n"
        "ranking problem. That's why we measure 'did we get ALL of them in the top-k'\n"
        "instead of accuracy (predicting 'not needed' for everything would be ~95% accurate!).")

# ---------------------------------------------------------------------------
header("3.5  What each gold column is used for (roles → graded labels)",
       "content (filter/sort/group/display) = label 2;  join-only or COUNT(col)-only = label 1.")
n_all = labels.n_gold_columns.sum()
n_content = labels.n_content_columns.sum()
role_counts = pd.Series([r.split("=", 1)[1] for lst in labels.gold_roles for r in lst]).value_counts()
meaning = {"filter": "WHERE / HAVING", "display": "only in the SELECT list", "sort": "ORDER BY",
           "group": "GROUP BY", "join": "only inside JOIN ... ON", "count": "only as COUNT(col)",
           "other": "elsewhere"}
roles = pd.DataFrame([{"role": r, "where it appears": meaning.get(r, r),
                       "label": 1 if r in ("join", "count") else 2, "gold columns": int(n),
                       "share": f"{n / n_all:.1%}"} for r, n in role_counts.items()])
print_df(roles, "what the gold columns are used for")
console.print(f"content (label 2): {n_content} ({n_content / n_all:.1%})   "
              f"join-only or COUNT-only (label 1): {n_all - n_content} ({(n_all - n_content) / n_all:.1%})")
no_content = (labels.n_content_columns == 0).sum()
console.print(f"questions with no content column at all (e.g. pure COUNT(*)): {no_content}")

ex = labels[labels.gold_join_columns.str.len() > 0].sample(1, random_state=5).iloc[0]
console.print(f"\n[bold yellow]example:[/bold yellow] {ex.question}")
print_sql(ex.SQL)
console.print(f"[green]content (2):[/green] {list(ex.gold_content_columns)}")
console.print(f"[yellow]join-only / COUNT-only (1):[/yellow] {list(ex.gold_join_columns)}")
console.print(f"[dim]roles: {list(ex.gold_roles)}[/dim]")

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist([labels.n_content_columns, labels.n_gold_columns - labels.n_content_columns],
        bins=range(0, labels.n_gold_columns.max() + 2), label=["content (2)", "join-only (1)"],
        color=["#1D9E75", "#EF9F27"])
ax.set_xlabel("columns per question")
ax.set_ylabel("questions")
ax.set_title("Content vs join-only gold columns per question")
ax.legend()
save_fig(fig, f"03_content_vs_join_{args.split}")
explain("Join-only columns (ids in JOIN ... ON) carry no meaning from the question: they're needed\n"
        "because their TABLE is needed, and the foreign-key fill (step 13) adds them. COUNT(col)-only\n"
        "columns are incidental: COUNT(*) gives the same answer. Both get label 1, so the ranker\n"
        "focuses on content columns. Graded labels (2 > 1 > 0) let LambdaRank learn that order.")

# ---------------------------------------------------------------------------
header("3.6  Which columns are needed most often?")
top = Counter(f"{r.db_id}: {c}" for _, r in labels.iterrows() for c in r.gold_columns).most_common(15)
print_df(pd.DataFrame(top, columns=["db: table.column", "questions"]), "most frequently needed")
explain("A few 'hub' columns (IDs, names, dates) appear constantly. 'How often is this column\n"
        "used across training questions' will be a useful feature (a prior).")

# ---------------------------------------------------------------------------
out_path = config.TABLE_DIR / f"labels_{args.split}.parquet"
labels.drop(columns=["_trace"]).to_parquet(out_path, index=False)
console.print(f"\n[bold green]✅ saved labels → {out_path.relative_to(config.ROOT)}[/bold green]")
