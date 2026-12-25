"""
STEP 18 — Run every generated query and the gold query on the real SQLite database, and score it.

Execution accuracy (EX), BIRD's official metric: a prediction is correct when it returns the same
SET of rows as the gold query (row order and duplicates ignored, exactly as BIRD's evaluator does):

    correct  ⇔  set(rows(predicted SQL)) == set(rows(gold SQL))

Floats are compared at 10 significant digits: equivalent queries that sum the same values in a
different order (e.g. AVG over a join) can differ in the last bits, and that isn't a wrong answer.

Queries run read-only with a time limit (30 s, or 3 × the gold query's own time if longer). Each answer gets one category:
    correct · wrong_result (ran, different rows) · empty_result (ran, no rows, gold had rows)
    unknown_column · unknown_table · ambiguous_column · syntax_error · other_error · timeout · no_sql
Questions whose GOLD query fails or times out are left out of EX (counted and shown).

    18.1  execution accuracy per condition
    18.2  how the wrong answers went wrong
    18.3  a few failures to read

Run:  python 18_execute_and_score.py --provider azure --set test     (after step 17 with the same options)
      python 18_execute_and_score.py --provider gold --set test      (pipeline check: must be 100%)
Out:  outputs/data/scored_<model tag>_<tag>_<set>.parquet
      outputs/data/gold_results_dev.pkl   (gold query results, computed once)
"""
import pickle
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from rich.panel import Panel

import config
from common import console, explain, header, load_schemas, parse_args, print_df, seed_everything
from llm_client import get_provider

CONDITIONS = ["full", "ours", "ours_plus", "bm25", "oracle"]
MAX_ROWS = 100_000


def _extra(p):
    p.add_argument("--provider", default="gold")
    p.add_argument("--model", default=None)
    p.add_argument("--set", dest="qset", default="promptdev", choices=["promptdev", "test", "noise"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--timeout", type=float, default=30.0,
                   help="seconds per predicted query (at least 3 × the gold query's time)")
    p.add_argument("--gold-timeout", type=float, default=180.0, help="seconds per gold query (run once)")
    p.add_argument("--workers", type=int, default=8)


args = parse_args("Execute and score generated SQL", extra=_extra)
seed_everything()
TAG = args.tag
prov = get_provider(args.provider, args.model)
gen_path = config.TABLE_DIR / f"generations_{prov.tag}_{TAG}_{args.qset}.parquet"
if args.limit:
    gen_path = gen_path.with_name(gen_path.stem + f"_limit{args.limit}.parquet")
if not gen_path.exists():
    console.print(f"[red]Missing {gen_path.name}. Run 17_generate_sql.py with the same options first.[/red]")
    raise SystemExit(1)
G = pd.read_parquet(gen_path)
schemas = load_schemas("dev", with_descriptions=False)
labels = pd.read_parquet(config.TABLE_DIR / "labels_dev.parquet").set_index("question_id")


def run_sql(db_id: str, sql: str, timeout: float | None = None) -> tuple[str, object, float]:
    """('ok', frozenset of rows) | ('timeout', None) | ('error', message) | ('db_missing', None); + seconds."""
    path = schemas[db_id].db_path
    if path is None or not path.exists():
        return "db_missing", None, 0.0
    t0 = time.time()
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = t0 + (timeout or args.timeout)
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 20_000)
    try:
        rows = con.execute(sql).fetchmany(MAX_ROWS)
        return "ok", frozenset(tuple(r) for r in rows), time.time() - t0
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e).lower():
            return "timeout", None, time.time() - t0
        return "error", str(e), time.time() - t0
    except Exception as e:                                       # noqa: BLE001
        return "error", f"{type(e).__name__}: {e}", time.time() - t0
    finally:
        con.close()


def norm(rows) -> frozenset:
    """Round floats to 10 significant digits: two equivalent queries that add the same numbers in a
    different order can differ in the last bits (AVG over a join), which exact comparison calls wrong."""
    return frozenset(tuple(float(f"{v:.10g}") if isinstance(v, float) else v for v in r) for r in rows)


def category(status: str, result, gold_rows) -> str:
    if status == "timeout":
        return "timeout"
    if status == "error":
        m = str(result).lower()
        for needle, cat in [("no such column", "unknown_column"), ("no such table", "unknown_table"),
                            ("ambiguous column", "ambiguous_column"), ("syntax error", "syntax_error"),
                            ("incomplete input", "syntax_error"), ("unrecognized token", "syntax_error")]:
            if needle in m:
                return cat
        return "other_error"
    if result == gold_rows or norm(result) == norm(gold_rows):
        return "correct"
    return "empty_result" if len(result) == 0 and len(gold_rows) > 0 else "wrong_result"


# ---------------------------------------------------------------------------
# Gold results (once per question, cached)
# ---------------------------------------------------------------------------
gold_cache_path = config.TABLE_DIR / "gold_results_dev.pkl"
gold_cache = pickle.loads(gold_cache_path.read_bytes()) if gold_cache_path.exists() else {}
need_gold = [q for q in G.question_id.unique() if q not in gold_cache]
if need_gold:
    console.print(f"running {len(need_gold):,} gold queries (once; cached for later runs)…")
    with ThreadPoolExecutor(args.workers) as pool:
        res = list(pool.map(lambda q: run_sql(labels.loc[q, "db_id"], labels.loc[q, "SQL"], args.gold_timeout), need_gold))
    for q, r in zip(need_gold, res):
        if r[0] != "db_missing":
            gold_cache[q] = r
    gold_cache_path.write_bytes(pickle.dumps(gold_cache))

# ---------------------------------------------------------------------------
# Predictions (identical SQL for the same question is run once)
# ---------------------------------------------------------------------------
G["sql"] = G.sql.fillna("")
uniq = G[G.sql != ""][["question_id", "db_id", "sql"]].drop_duplicates()
console.print(f"running {len(uniq):,} distinct predicted queries ({len(G):,} answers)…")
t0 = time.time()
with ThreadPoolExecutor(args.workers) as pool:
    # a prediction gets max(--timeout, 3 × the gold query's own time): a slow-but-correct query isn't failed
    res = list(pool.map(lambda r: run_sql(r[1], r[2], max(args.timeout, 3 * gold_cache.get(r[0], (0, 0, 0))[2])),
                        uniq.itertuples(index=False)))
pred = {(q, s): r for (q, _, s), r in zip(uniq.itertuples(index=False), res)}
console.print(f"done in {time.time() - t0:.0f}s")

rows = []
for r in G.itertuples():
    g = gold_cache.get(r.question_id)
    rec = {"gold_status": g[0] if g else "db_missing"}
    if not r.sql:
        rec.update(status="no_sql", category="no_sql", n_rows=0, exec_s=0.0, exact=False)
    else:
        st, result, secs = pred[(r.question_id, r.sql)]
        rec.update(status=st, n_rows=len(result) if st == "ok" else 0, exec_s=round(secs, 3),
                   error_msg=str(result)[:200] if st == "error" else "")
        rec["category"] = "db_missing" if st == "db_missing" else \
            (category(st, result, g[1]) if g and g[0] == "ok" else "gold_failed")
        rec["exact"] = bool(st == "ok" and g and g[0] == "ok" and result == g[1])   # BIRD's script: no float rounding
    rec["gold_rows"] = len(g[1]) if g and g[0] == "ok" else None
    rows.append(rec)
S = pd.concat([G.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
S["scored"] = ~S.category.isin(["db_missing", "gold_failed"])
S["correct"] = (S.category == "correct").where(S.scored)

# ---------------------------------------------------------------------------
header(f"18.1  Execution accuracy: {prov.tag}, set = {args.qset}")
skipped = S[~S.scored].groupby("category").question_id.nunique()
if len(skipped):
    console.print(f"[yellow]left out of EX: {dict(skipped)} questions "
                  f"(db_missing = SQLite file not on this machine; gold_failed = gold query errored or timed out)[/yellow]")
ex = (S[S.scored].groupby(["condition", "repeat"]).correct.agg(["mean", "size"])
      .rename(columns={"mean": "EX", "size": "questions"}).reset_index())
ex["condition"] = pd.Categorical(ex.condition, CONDITIONS)
print_df(ex.sort_values(["repeat", "condition"]).assign(EX=lambda d: (d.EX * 100).round(1)), "EX (%)")
if prov.is_test:
    expect = "100% for every condition" if prov.name == "gold" else "EX = the condition's schema coverage"
    explain(f"Pipeline check with the '{prov.name}' test provider: expect {expect}.\n"
            "Anything else means the scorer, not the LLM, has a bug.")

# ---------------------------------------------------------------------------
header("18.2  How the answers went wrong")
cat = pd.crosstab(S[S.scored & (S.repeat == 0)].condition, S[S.scored & (S.repeat == 0)].category, normalize="index")
cat = (cat * 100).round(1).reindex([c for c in CONDITIONS if c in cat.index])
order = [c for c in ["correct", "wrong_result", "empty_result", "unknown_column", "unknown_table", "ambiguous_column",
                     "syntax_error", "other_error", "timeout", "no_sql"] if c in cat.columns]
print_df(cat[order].reset_index(), "% of answers per category")
explain("unknown_column / unknown_table: the LLM used a name not in the database, often a column it\n"
        "was NOT shown and guessed. wrong_result: valid SQL, wrong answer (wrong filter, join or\n"
        "aggregation). Smaller schemas should cut the first kind and can raise it when coverage misses.")

# ---------------------------------------------------------------------------
header("18.3  A few failures to read")
bad = S[S.scored & (S.category != "correct") & (S.repeat == 0)]
for _, r in bad.sample(min(3, len(bad)), random_state=config.SEED).iterrows():
    console.print(Panel(f"[bold yellow]Q{r.question_id} ({r.db_id}, {r.condition}):[/bold yellow] "
                        f"{labels.loc[r.question_id, 'question']}\n[red]predicted:[/red] {r.sql[:400]}\n"
                        f"[green]gold:[/green] {labels.loc[r.question_id, 'SQL'][:400]}\n"
                        f"[dim]{r.category} {r.get('error_msg', '') or ''}[/dim]", expand=False))

out = gen_path.with_name(gen_path.name.replace("generations_", "scored_"))
S.drop(columns=["raw"], errors="ignore").to_parquet(out, index=False)
console.print(f"\n[bold green]✅ saved → {out.relative_to(config.ROOT)}[/bold green]")
