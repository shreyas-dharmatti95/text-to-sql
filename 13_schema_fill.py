"""
STEP 13 — From ranked columns to the final schema the LLM sees (finishing level 1).

The ranker orders columns. The LLM needs a schema it can write a JOIN against. For each question:

    top-k columns  ──►  their tables  ──►  connect tables via shortest foreign-key paths
                                           (+ bridge tables + the key columns of each join)
                                      ──►  + primary keys of the chosen tables
                                      ──►  final schema

We compare three versions (top-k only / + FK fill / + FK fill + PKs), for the trained model and
for BM25, and measure FINAL coverage: does the schema contain EVERY column the gold SQL uses?
That is what decides whether the LLM can possibly write the right query.

Run:  python 13_schema_fill.py                 (needs step 9)
      python 13_schema_fill.py --target 0.95   (coverage target for choosing k)
      python 13_schema_fill.py --qid 895
Out:  outputs/data/selected_schema_<tag>.parquet   (the chosen schema per question)
      outputs/data/coverage_by_role_<tag>.parquet  (per gold column: role, covered?)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.panel import Panel

import config
from common import console, explain, header, load_schemas, parse_args, print_df, save_fig, seed_everything
from schema_select import fk_graph, primary_keys, select_schema


def _extra(p):
    p.add_argument("--target", type=float, default=0.90, help="coverage target used to choose k")
    p.add_argument("--qid", type=int, default=89, help="question to walk through")


args = parse_args("Foreign-key fill and final schema coverage", extra=_extra)
seed_everything()
oof_path = config.TABLE_DIR / f"oof_scores_{args.tag}.parquet"
if not oof_path.exists():
    console.print(f"[red]Missing {oof_path}. Run 09_train_ranker.py first.[/red]")
    raise SystemExit(1)
oof = pd.read_parquet(oof_path)
labels = pd.read_parquet(config.TABLE_DIR / f"labels_{args.split}.parquet").set_index("question_id")
schemas = load_schemas(args.split, with_descriptions=False)
graphs = {db: fk_graph(s) for db, s in schemas.items()}
pks = {db: primary_keys(s) for db, s in schemas.items()}
db_size = {db: len(s.columns) for db, s in schemas.items()}

oof["key"] = list(zip(oof.table.str.lower(), oof.column.str.lower()))
RANKERS = {"model": "score_lambdarank", "bm25": "bm25_qe"}
VARIANTS = [("top-k only", False, False), ("+ FK fill", True, False), ("+ FK fill + PKs", True, True)]
KS = [2, 3, 5, 8, 10, 12, 15, 20, 25, 30]

# ranked column lists per question and ranker (ties: stable order by table, column)
ranked = {}
for qid, g in oof.groupby("question_id"):
    for nm, col in RANKERS.items():
        ranked[(qid, nm)] = list(g.sort_values([col, "table", "column"], ascending=[False, True, True]).key)


def gold_sets(qid):
    q = labels.loc[qid]
    to_key = lambda s: tuple(s.split(".", 1))
    return {to_key(c) for c in q.gold_columns}, {to_key(c) for c in q.gold_content_columns}, set(q.gold_tables)


# ---------------------------------------------------------------------------
header("13.1  Computing schemas for every question, ranker, variant and k")
rows = []
for qid in labels.index:
    db = labels.loc[qid, "db_id"]
    gold_all, gold_con, gold_tab = gold_sets(qid)
    for nm in RANKERS:
        for vname, fill, add_pk in VARIANTS:
            for k in KS:
                sel = select_schema(ranked[(qid, nm)], graphs[db], pks[db], k, fill=fill, add_pk=add_pk)
                rows.append({"question_id": qid, "db_id": db, "ranker": nm, "variant": vname, "k": k,
                             "size": len(sel["columns"]), "tables": len(sel["tables"]),
                             "db_columns": db_size[db],
                             "cov_all": gold_all <= sel["columns"],
                             "cov_content": gold_con <= sel["columns"],
                             "cov_tables": gold_tab <= sel["tables"],
                             "added_tables": len(sel["added_tables"]), "added_keys": len(sel["added_keys"])})
res = pd.DataFrame(rows)
console.print(f"{len(res):,} schemas built ({labels.shape[0]:,} questions × 2 rankers × 3 variants × {len(KS)} k)")

# ---------------------------------------------------------------------------
header("13.2  Final coverage at k = 10",
       "cov_all = the schema contains EVERY column the gold SQL uses (content + join keys).")
at10 = (res[res.k == 10].groupby(["ranker", "variant"], sort=False)
        .agg(**{"all gold covered": ("cov_all", "mean"), "content covered": ("cov_content", "mean"),
                "tables covered": ("cov_tables", "mean"), "avg columns shown": ("size", "mean"),
                "avg tables": ("tables", "mean"), "avg keys added": ("added_keys", "mean"),
                "avg bridge tables": ("added_tables", "mean")}).round(3).reset_index())
print_df(at10, "k = 10 top-ranked columns, then filled")
explain("'top-k only' misses join keys; the FK fill adds exactly the keys needed to connect the\n"
        "chosen tables (plus any bridge tables), so 'all gold covered' jumps, for a few extra columns.\n"
        "Adding primary keys catches COUNT(id)-style uses at a small size cost.")

# ---------------------------------------------------------------------------
header("13.3  The trade-off: coverage vs how many columns the LLM must read")
curves = res.groupby(["ranker", "variant", "k"], sort=False).agg(
    cov=("cov_all", "mean"), size=("size", "mean")).reset_index()
fig, ax = plt.subplots(figsize=(9, 5))
style = {"model": "#1D9E75", "bm25": "#534AB7"}
ls = {"top-k only": ":", "+ FK fill": "--", "+ FK fill + PKs": "-"}
for (nm, v), g in curves.groupby(["ranker", "variant"], sort=False):
    ax.plot(g["size"], g["cov"], ls[v], marker="o", ms=3, color=style[nm], label=f"{nm}: {v}")
full_size = labels.db_id.map(db_size).mean()
ax.scatter([full_size], [1.0], marker="*", s=160, color="#D85A30", zorder=5, label="whole schema")
ax.set_xlabel("average number of columns shown to the LLM")
ax.set_ylabel("share of questions with ALL gold columns in the schema")
ax.set_ylim(0, 1.02)
ax.set_title("Final schema coverage vs schema size (each point = one k)")
ax.legend(fontsize=8, loc="lower right")
save_fig(fig, f"13_coverage_vs_size_{args.tag}")
explain(f"The star is 'show everything': 100% coverage but ~{full_size:.0f} columns. The goal is the\n"
        "curve that gets close to 1.0 with as few columns as possible: up and to the LEFT.")

# ---------------------------------------------------------------------------
header(f"13.4  Choosing k: smallest k reaching {args.target:.0%} full coverage")
pick_rows, chosen = [], {}
for (nm, v), g in res.groupby(["ranker", "variant"], sort=False):
    cov_by_k = g.groupby("k").cov_all.mean()
    ok = cov_by_k[cov_by_k >= args.target]
    k_star = int(ok.index.min()) if len(ok) else None
    gk = g[g.k == k_star] if k_star else g[g.k == max(KS)]
    pick_rows.append({"ranker": nm, "variant": v, "k": k_star if k_star else f">{max(KS)}",
                      "coverage": round(gk.cov_all.mean(), 3), "avg columns": round(gk["size"].mean(), 1),
                      "% of database shown": f"{(gk['size'] / gk.db_columns).mean():.0%}"})
    chosen[(nm, v)] = k_star
print_df(pd.DataFrame(pick_rows), "operating points (lower 'avg columns' at the same coverage = better)")
K_STAR = chosen[("model", "+ FK fill + PKs")] or max(KS)
explain(f"For the trained model with fill + PKs we pick k = {K_STAR}: the LLM sees a fraction of the\n"
        "database, and the gold columns are all there for the target share of questions.")

# ---------------------------------------------------------------------------
header(f"13.5  Walkthrough: question {args.qid} with the model, k = 5 and k = {K_STAR}")
qid = args.qid if args.qid in labels.index else int(labels.index[0])
q = labels.loc[qid]
gold_all, gold_con, _ = gold_sets(qid)
console.print(Panel(f"[bold yellow]Q:[/bold yellow] {q.question}\n[dim]{q.db_id}, "
                    f"{db_size[q.db_id]} columns[/dim]", expand=False))
for k in dict.fromkeys([5, K_STAR]):
    sel = select_schema(ranked[(qid, "model")], graphs[q.db_id], pks[q.db_id], k, fill=True, add_pk=True)
    top = set(ranked[(qid, "model")][:k])
    rows = []
    for t, c in sorted(sel["columns"]):
        why = "top-k" if (t, c) in top else ("join key (fill)" if (t, c) in sel["added_keys"] else "")
        if (t, c) in sel["added_keys"] and (t, c) not in top and c in pks[q.db_id].get(t, []):
            why = "join key / PK (fill)"
        rows.append({"column": f"{t}.{c}", "why it's in": why,
                     "gold?": "★ content" if (t, c) in gold_con else ("☆ join" if (t, c) in gold_all else "")})
    missing = sorted(f"{t}.{c}" for t, c in gold_all - sel["columns"])
    print_df(pd.DataFrame(rows), f"k = {k}: {len(sel['columns'])} columns, tables {sorted(sel['tables'])}, "
                                 f"bridge tables added {sel['added_tables'] or 'none'}", highlight_col="gold?")
    console.print(f"   all gold covered: [bold]{'yes' if not missing else 'NO, missing ' + str(missing)}[/bold]\n")

# ---------------------------------------------------------------------------
header(f"13.6  Why do some questions still miss? (model, fill + PKs, k = {K_STAR})")
miss = res[(res.ranker == "model") & (res.variant == "+ FK fill + PKs") & (res.k == K_STAR) & ~res.cov_all]
reasons = {"gold table not chosen": 0, "table chosen, content column not in top-k": 0,
           "join key not declared as a foreign key": 0, "other": 0}
fk_cols = {db: {(t1, c1) for nb in g.values() for es in nb.values() for t1, c1, t2, c2 in es} |
           {(t2, c2) for nb in g.values() for es in nb.values() for t1, c1, t2, c2 in es}
           for db, g in graphs.items()}
for qid_ in miss.question_id:
    db = labels.loc[qid_, "db_id"]
    gold_all, gold_con, gold_tab = gold_sets(qid_)
    sel = select_schema(ranked[(qid_, "model")], graphs[db], pks[db], K_STAR, fill=True, add_pk=True)
    missing = gold_all - sel["columns"]
    if not gold_tab <= sel["tables"]:
        reasons["gold table not chosen"] += 1
    elif missing & gold_con:
        reasons["table chosen, content column not in top-k"] += 1
    elif any(m not in fk_cols[db] for m in missing):
        reasons["join key not declared as a foreign key"] += 1
    else:
        reasons["other"] += 1
print_df(pd.DataFrame([{"reason (first that applies)": r, "questions": n,
                        "share of misses": f"{n / max(len(miss), 1):.0%}"} for r, n in reasons.items()]),
         f"{len(miss)} of {labels.shape[0]} questions not fully covered")
explain("'join key not declared as a foreign key' means the gold SQL joins on columns that BIRD's\n"
        "schema doesn't list as a foreign key, so no FK fill can find that join. Those are limits of\n"
        "the schema metadata, not of the ranker. Step 14 digs into the rest.")

# ---------------------------------------------------------------------------
header(f"13.7  Coverage by column role and by database (fill + PKs)",
       "Which KIND of gold column goes missing? And is the average hiding a bad database?")
K_BM25 = chosen[("bm25", "+ FK fill + PKs")] or max(KS)
SETTINGS = [("model", K_STAR, f"model, k={K_STAR}"), ("bm25", K_STAR, f"bm25, k={K_STAR}"),
            ("bm25", K_BM25, f"bm25, k={K_BM25} (its own {args.target:.0%} point)")]
col_rows = []
for qid_ in labels.index:
    db = labels.loc[qid_, "db_id"]
    roles = dict(r.lower().rsplit("=", 1) for r in labels.loc[qid_, "gold_roles"])
    for nm, k, label in SETTINGS:
        sel = select_schema(ranked[(qid_, nm)], graphs[db], pks[db], k, fill=True, add_pk=True)
        for tc, role in roles.items():
            col_rows.append({"question_id": qid_, "db_id": db, "setting": label, "role": role,
                             "covered": tuple(tc.split(".", 1)) in sel["columns"]})
cols = pd.DataFrame(col_rows)
role_order = ["filter", "display", "sort", "group", "count", "join", "other"]
by_role = (cols.pivot_table(index="role", columns="setting", values="covered", aggfunc="mean")
           .reindex([r for r in role_order if r in set(cols.role)])[[s[2] for s in SETTINGS]])
by_role.insert(0, "gold columns", cols[cols.setting == SETTINGS[0][2]].role.value_counts())
print_df(by_role.round(3).reset_index(), "share of gold columns (by role) that are in the final schema")
q_role = (cols.groupby(["setting", "question_id", "role"]).covered.all().reset_index()
          .pivot_table(index="role", columns="setting", values="covered", aggfunc="mean")
          .reindex(by_role.index)[[s[2] for s in SETTINGS]])
print_df(q_role.round(3).reset_index(), "share of questions whose columns of that role are ALL in the schema")
explain("A role whose coverage lags the rest is a blind spot of the features. Display columns\n"
        "('who…' → name) and sort columns ('earliest…' → date) are what step 08b targets.")

fig, ax = plt.subplots(figsize=(9, 4))
xs = np.arange(len(by_role))
for j, (s_, c) in enumerate(zip([s[2] for s in SETTINGS], ["#1D9E75", "#534AB7", "#AFA9EC"])):
    ax.bar(xs + (j - 1) * 0.27, by_role[s_], width=0.27, color=c, label=s_)
ax.set_xticks(xs)
ax.set_xticklabels([f"{r}\n(n={n})" for r, n in zip(by_role.index, by_role["gold columns"])])
ax.set_ylim(0, 1.02)
ax.set_ylabel("share of gold columns in schema")
ax.set_title("Final schema coverage by the column's role in the gold SQL")
ax.legend(fontsize=8, loc="lower left")
save_fig(fig, f"13_coverage_by_role_{args.tag}")

per_db = (res[(res.variant == "+ FK fill + PKs") &
              (((res.ranker == "model") & (res.k == K_STAR)) | ((res.ranker == "bm25") & (res.k == K_BM25)))]
          .groupby(["db_id", "ranker"]).agg(cov=("cov_all", "mean"), size=("size", "mean"))
          .unstack("ranker"))
per_db.columns = [f"{a} {b}" for a, b in per_db.columns]
per_db["questions"] = labels.db_id.value_counts()
per_db["db columns"] = pd.Series(db_size)
per_db = per_db.sort_values("cov model")
print_df(per_db.round(3).reset_index(),
         f"per database: model at k={K_STAR} vs bm25 at k={K_BM25} (cov = all gold covered)")
micro = res[(res.ranker == "model") & (res.variant == "+ FK fill + PKs") & (res.k == K_STAR)].cov_all.mean()
console.print(f"model coverage  micro (average over questions): [bold]{micro:.3f}[/bold]   "
              f"macro (average over databases): [bold]{per_db['cov model'].mean():.3f}[/bold]   "
              f"worst database: [bold]{per_db['cov model'].min():.3f}[/bold] ({per_db.index[0]})")
explain("Micro weights big databases more (more questions). Macro gives each database one vote,\n"
        "closer to 'how well does this work on a NEW database?'. A big gap means a few databases\n"
        "drive the headline number.")
cols.to_parquet(config.TABLE_DIR / f"coverage_by_role_{args.tag}.parquet", index=False)

# ---------------------------------------------------------------------------
final = []
for qid_ in labels.index:
    db = labels.loc[qid_, "db_id"]
    sel = select_schema(ranked[(qid_, "model")], graphs[db], pks[db], K_STAR, fill=True, add_pk=True)
    gold_all, gold_con, _ = gold_sets(qid_)
    final.append({"question_id": qid_, "db_id": db, "k": K_STAR,
                  "columns": sorted(f"{t}.{c}" for t, c in sel["columns"]), "tables": sorted(sel["tables"]),
                  "n_columns": len(sel["columns"]), "covers_all_gold": gold_all <= sel["columns"],
                  "covers_content": gold_con <= sel["columns"]})
out = config.TABLE_DIR / f"selected_schema_{args.tag}.parquet"
pd.DataFrame(final).to_parquet(out, index=False)
console.print(f"\n[bold green]✅ saved the chosen schema for every question → {out.relative_to(config.ROOT)}[/bold green]")
