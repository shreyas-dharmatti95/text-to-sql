"""
STEP 14 — Error analysis: why does the final schema still miss some gold columns?

Takes the chosen schema from step 13 (model + FK fill + PKs at the chosen k) and, for every
gold column that didn't make it in, collects what the model saw and assigns an automatic cause:

    no signal          : BM25 = 0 AND no value match. The question refers to it only implicitly
                         or with a synonym ("youngest" → birth date). Needs a new kind of feature.
    outranked          : it HAD a signal, but other columns scored higher. A ranking problem.
    near miss          : ranked just past k (within 5). Showing a few more columns would fix it.
    undeclared join    : a join key the schema doesn't list as a foreign key, so FK fill can't add it.
    table not chosen   : none of its table's columns ranked high enough (join keys of a missed table).

It then exports every miss to a CSV with an empty 'manual_label' column, so you can hand-label
~50 of them (e.g. synonym / value format / cryptic name / gold SQL looks wrong).

Run:  python 14_error_analysis.py                (needs steps 6–9 and 13)
Out:  outputs/data/errors_<tag>.csv
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.panel import Panel

import config
from common import console, explain, header, load_schemas, parse_args, print_df, print_sql, save_fig, seed_everything
from schema_select import fk_graph
from text_features import column_document

args = parse_args("Error analysis of the final schema")
seed_everything()
need = {"oof": config.TABLE_DIR / f"oof_scores_{args.tag}.parquet",
        "schema": config.TABLE_DIR / f"selected_schema_{args.tag}.parquet",
        "bm25": config.TABLE_DIR / f"feat_bm25_{args.tag}.parquet",
        "table": config.TABLE_DIR / f"feat_table_{args.tag}.parquet"}
for nm, p in need.items():
    if not p.exists():
        console.print(f"[red]Missing {p}. Run steps 06–09 and 13 first.[/red]")
        raise SystemExit(1)
keys = ["question_id", "table", "column"]
df = (pd.read_parquet(need["oof"])
      .merge(pd.read_parquet(need["bm25"])[keys + ["bm25_q", "bm25_ev"]], on=keys)
      .merge(pd.read_parquet(need["table"])[keys + ["val_best"]], on=keys))
df["model_rank"] = df.groupby("question_id").score_lambdarank.rank(ascending=False, method="first").astype(int)
df["key"] = df.table.str.lower() + "." + df.column.str.lower()
sel = pd.read_parquet(need["schema"]).set_index("question_id")
K = int(sel.k.iloc[0])
labels = pd.read_parquet(config.TABLE_DIR / f"labels_{args.split}.parquet").set_index("question_id")
if args.no_evidence:
    labels["evidence"] = ""
schemas = load_schemas(args.split)
docs = {(db, c.table.lower(), c.name.lower()): column_document(c) for db, s in schemas.items() for c in s.columns}
has_desc = {(db, c.table.lower(), c.name.lower()): bool(c.description or c.value_description)
            for db, s in schemas.items() for c in s.columns}
fk_cols = {}
for db, s in schemas.items():
    g = fk_graph(s)
    fk_cols[db] = {f"{t1}.{c1}" for nb in g.values() for es in nb.values() for t1, c1, _, _ in es} | \
                  {f"{t2}.{c2}" for nb in g.values() for es in nb.values() for _, _, t2, c2 in es}

# ---------------------------------------------------------------------------
header(f"14.1  Collecting every missed gold column (operating point: k = {K}, model + FK fill + PKs)")
rows = []
for qid, r in sel[~sel.covers_all_gold].iterrows():
    q = labels.loc[qid]
    g = df[df.question_id == qid]
    chosen_cols, chosen_tables = set(r["columns"]), set(r["tables"])
    roles = dict(x.lower().rsplit("=", 1) for x in q.gold_roles)      # from step 03
    for gc in q.gold_columns:
        if gc in chosen_cols:
            continue
        row = g[g.key == gc].iloc[0]
        t, c = gc.split(".", 1)
        role = roles.get(gc, "other")
        kind = role if role in ("join", "count") else "content"
        if kind != "content" and t not in chosen_tables:
            cause = "table not chosen"
        elif kind == "join" and gc not in fk_cols[q.db_id]:
            cause = "undeclared join"
        elif row.bm25_qe == 0 and row.val_best == 0:
            cause = "no signal"
        elif row.model_rank <= K + 5:
            cause = "near miss"
        else:
            cause = "outranked"
        above = g[(g.model_rank < row.model_rank) & (g.label_graded == 0)].nsmallest(3, "model_rank")
        rows.append({"question_id": qid, "db_id": q.db_id, "question": q.question, "evidence": q.evidence,
                     "SQL": q.SQL, "missing_column": gc, "role": role, "kind": kind,
                     "auto_cause": cause,
                     "model_rank": int(row.model_rank), "k": K, "table_chosen": t in chosen_tables,
                     "bm25_q": round(row.bm25_q, 2), "bm25_ev": round(row.bm25_ev, 2),
                     "val_best": round(row.val_best, 2), "has_description": has_desc[(q.db_id, t, c)],
                     "column_document": docs[(q.db_id, t, c)][:150],
                     "outranked_by": ", ".join(above.key), "manual_label": "", "notes": ""})
err = pd.DataFrame(rows)
n_q = sel.shape[0]
console.print(f"questions not fully covered: [bold]{(~sel.covers_all_gold).sum()}[/bold] of {n_q} "
              f"({(~sel.covers_all_gold).mean():.1%});  missed gold columns: [bold]{len(err)}[/bold]")

# ---------------------------------------------------------------------------
header("14.2  Causes")
cause_tab = (err.groupby(["auto_cause", "kind"]).size().unstack(fill_value=0)
             .assign(total=lambda d: d.sum(axis=1)).sort_values("total", ascending=False))
cause_tab["share"] = (cause_tab.total / cause_tab.total.sum()).map("{:.0%}".format)
print_df(cause_tab.reset_index(), "missed gold columns by automatic cause and kind")
role_tab = err.groupby(["role", "auto_cause"]).size().unstack(fill_value=0)
role_tab.insert(0, "missed", role_tab.sum(axis=1))
all_roles = pd.Series([x.rsplit("=", 1)[1] for rs in labels.gold_roles for x in rs]).value_counts()
role_tab.insert(1, "miss rate", (role_tab.missed / all_roles.reindex(role_tab.index)).map("{:.1%}".format))
print_df(role_tab.sort_values("missed", ascending=False).reset_index(),
         "missed gold columns by their role in the gold SQL (miss rate = missed ÷ all gold columns of that role)")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
ct = cause_tab.total.sort_values()
axes[0].barh(ct.index, ct.values, color="#D85A30")
axes[0].set_title("missed gold columns by cause")
ranks = err[err.kind == "content"].model_rank
axes[1].hist(ranks, bins=range(K, int(ranks.max()) + 3, 2) if len(ranks) else 10, color="#534AB7")
axes[1].axvline(K, color="black", ls="--", lw=1)
axes[1].set_title(f"model rank of missed CONTENT columns (k = {K})")
axes[1].set_xlabel("rank within question")
save_fig(fig, f"14_error_causes_{args.tag}")
explain("'near miss' and 'outranked' are ranking problems: better features or a larger k fix them.\n"
        "'no signal' needs a new kind of evidence (synonyms, embeddings). 'undeclared join' and\n"
        "'table not chosen' are about the schema graph and table selection, not column scores.")

# ---------------------------------------------------------------------------
header("14.3  Which databases produce the misses?")
per_db = pd.DataFrame({"questions": sel.groupby("db_id").size(),
                       "not covered": (~sel.covers_all_gold).groupby(sel.db_id).sum()})
per_db["miss rate"] = (per_db["not covered"] / per_db.questions).round(3)
top_cause = err.groupby("db_id").auto_cause.agg(lambda s: s.value_counts().index[0])
per_db["most common cause"] = top_cause.reindex(per_db.index).fillna("—")
print_df(per_db.sort_values("miss rate", ascending=False).reset_index(), "per database")

# ---------------------------------------------------------------------------
header("14.4  What do missed columns look like?")
print_df(pd.DataFrame([
    {"property": "has a description in BIRD", "missed columns": f"{err.has_description.mean():.0%}",
     "all gold columns": f"{np.mean([has_desc[(labels.loc[q, 'db_id'], *g.split('.', 1))] for q in labels.index for g in labels.loc[q, 'gold_columns']]):.0%}"},
    {"property": "BM25 on question > 0", "missed columns": f"{(err.bm25_q > 0).mean():.0%}", "all gold columns": "—"},
    {"property": "value match", "missed columns": f"{(err.val_best > 0).mean():.0%}", "all gold columns": "—"},
    {"property": "its table was chosen", "missed columns": f"{err.table_chosen.mean():.0%}", "all gold columns": "—"},
]), "missed gold columns vs all gold columns")

# ---------------------------------------------------------------------------
header("14.5  Examples of each cause")
for cause in cause_tab.index:
    ex = err[err.auto_cause == cause].sample(min(3, (err.auto_cause == cause).sum()), random_state=3)
    print_df(ex[["question_id", "question", "missing_column", "model_rank", "outranked_by"]],
             f"{cause} ({(err.auto_cause == cause).sum()} columns)", max_width=55)

one = err[err.auto_cause.isin(["outranked", "no signal"])]
if len(one):
    r = one.sample(1, random_state=8).iloc[0]
    header(f"14.6  One miss in full: question {r.question_id}")
    console.print(Panel(f"[bold yellow]Q:[/bold yellow] {r.question}\n[bold cyan]evidence:[/bold cyan] "
                        f"{r.evidence or '(none)'}", expand=False))
    print_sql(r.SQL)
    console.print(f"missing: [bold]{r.missing_column}[/bold] ({r.kind}), model rank {r.model_rank} (k = {K})")
    console.print(f"its document: {r.column_document}")
    console.print(f"BM25 question / evidence: {r.bm25_q} / {r.bm25_ev}   value match: {r.val_best}")
    console.print(f"columns ranked above it that the SQL doesn't use: {r.outranked_by}")
    explain("Reading single cases like this is how you find what the features can't see yet.\n"
            "Open the CSV, read ~50 misses, and fill in 'manual_label' with your own categories.")

# ---------------------------------------------------------------------------
out = config.TABLE_DIR / f"errors_{args.tag}.csv"
err.sort_values(["auto_cause", "db_id", "question_id"]).to_csv(out, index=False)
console.print(f"\n[bold green]✅ saved {len(err)} missed columns for hand-labelling → "
              f"{out.relative_to(config.ROOT)}[/bold green]")
