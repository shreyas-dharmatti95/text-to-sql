"""
STEP 7 — Value-matching features: does the question mention something stored IN a column?

BM25 (step 6) only reads names and descriptions. Many questions instead mention DATA:
    "Lewis Hamilton"        → drivers.forename / drivers.surname contain those values
    "east Bohemia"          → district.A3 contains 'east Bohemia'
    'POPLATEK PO OBRATU'    → account.frequency contains it (quoted in the evidence)
    "in 2019"               → a column whose numbers / dates include 2019

    SQLite ──distinct values──► value index ─┐
                                             ├─► per-column match features
    question / evidence ──phrases, numbers──┘

New feature columns (one row per question × column):
    val_q_exact    a question phrase (1–6 words) is exactly a value of this column
    val_q_words    length in words of the longest matching phrase (longer = less accidental)
    val_q_spec     specificity: 1 / (#columns in the DB containing that value), 1 = unique
    val_q_n        how many different question phrases matched
    val_ev_exact   an evidence phrase is a value of this column
    val_quoted     a 'quoted string' from question/evidence is a value of this column
    num_exact      a number in question/evidence is a value of this column
    num_spec       1 / (#columns containing that number); '2' is in dozens of id columns, '2006' in few
    num_in_range   a number falls inside this numeric column's [min, max]
    year_in_dates  a year (1900–2100) appears in this column's date strings
    col_*          static facts: log #distinct values, numeric?, long free text?, truncated?

Output: outputs/data/feat_values_<split>.parquet   (keyed by question_id, table, column)
Cache : outputs/data/values_<split>.pkl            (distinct values; first run reads SQLite)

Run:  python 07_features_values.py              (needs steps 3–4; step 6 for the comparison)
      python 07_features_values.py --qid 895            (the Lewis Hamilton question)
      python 07_features_values.py --rebuild-values     (re-read SQLite instead of the cache)
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.panel import Panel

import config
from common import (console, evaluate_ranking, explain, header, load_schemas, parse_args,
                    print_df, print_sql, save_fig, seed_everything)
from value_index import (build_phrase_index, column_profile, load_values, match_question, numbers,
                         query_phrases, quoted_strings)

def _extra(p):
    p.add_argument("--qid", type=int, default=89, help="question to walk through")
    p.add_argument("--rebuild-values", action="store_true",
                   help="ignore the cached distinct values and re-read every SQLite file")


args = parse_args("Value-matching features", extra=_extra)
seed_everything()

cand_path = config.TABLE_DIR / f"candidates_{args.split}.parquet"
labels_path = config.TABLE_DIR / f"labels_{args.split}.parquet"
for p in (cand_path, labels_path):
    if not p.exists():
        console.print(f"[red]Missing {p}. Run 03 and 04 first.[/red]")
        raise SystemExit(1)
cand = pd.read_parquet(cand_path)
labels = pd.read_parquet(labels_path).set_index("question_id")
if args.no_evidence:
    labels["evidence"] = ""
    console.print("[yellow]--no-evidence: evidence hints are ignored; output tagged _noev[/yellow]")
schemas = load_schemas(args.split, with_descriptions=False)

# ---------------------------------------------------------------------------
header("7.0  Reading distinct values from every database",
       "First run reads SQLite (big databases take a while); later runs load the cache.")
t0 = time.time()
if args.rebuild_values:
    (config.TABLE_DIR / f"values_{args.split}.pkl").unlink(missing_ok=True)
values = load_values(args.split, schemas, log=console.print)
indexes = {db: build_phrase_index(v) for db, v in values.items()}
console.print(f"done in {time.time() - t0:.1f}s   "
              f"({sum(len(v) for v in values.values()):,} columns, "
              f"{sum(len(i) for i in indexes.values()):,} distinct indexed values)")

qid = args.qid if args.qid in labels.index else int(labels.sample(1, random_state=4).index[0])
ex = labels.loc[qid]


def gold_mark(q, key) -> str:
    k = f"{key[0]}.{key[1]}"
    return "★ content" if k in set(q.gold_content_columns) else ("☆ join" if k in set(q.gold_columns) else "")


# ---------------------------------------------------------------------------
header(f"7.1  What's inside the columns of '{ex.db_id}'",
       "Distinct values per column. Short text values go into the index; long free text is skipped.")
if ex.db_id in values:
    rows = []
    for key, cv in values[ex.db_id].items():
        if gold_mark(ex, key) or len(rows) < 10:
            rows.append({"column": f"{key[0]}.{key[1]}", "gold?": gold_mark(ex, key),
                         "#distinct": f"{cv.n_distinct}{'+' if cv.truncated else ''}",
                         "numeric": "yes" if cv.is_numeric else "",
                         "range": f"{cv.num_min:g} … {cv.num_max:g}" if cv.is_numeric else "",
                         "long text": "yes" if cv.is_long_text else "",
                         "sample values": ", ".join(str(s)[:18] for s in cv.samples[:4])})
    print_df(pd.DataFrame(rows), "column contents (gold columns always shown)", max_rows=25, max_width=60)
    explain("'#distinct' with a + means there are more than we read (we cap at 10,000).\n"
            "Columns of IDs or free text have huge counts; category-like columns (region, gender,\n"
            "frequency) have few values, and those are exactly the ones questions mention by value.")

# ---------------------------------------------------------------------------
header(f"7.2  What the question offers to match (question {qid})")
console.print(Panel(f"[bold yellow]Q:[/bold yellow] {ex.question}\n[bold cyan]evidence:[/bold cyan] "
                    f"{ex.evidence or '(none)'}", expand=False))
phr = query_phrases(ex.question)
print_df(pd.DataFrame([
    {"source": "question phrases (1–6 words)", "count": len(phr), "examples": " | ".join(phr[:8]) + " …"},
    {"source": "quoted strings", "count": len(quoted_strings(ex.question) + quoted_strings(ex.evidence)),
     "examples": " | ".join(quoted_strings(ex.question) + quoted_strings(ex.evidence))},
    {"source": "numbers", "count": len(numbers(ex.question) + numbers(ex.evidence)),
     "examples": " | ".join(f"{x:g}" for x in numbers(ex.question) + numbers(ex.evidence))},
]), "candidates to look up in the value index", max_width=90)
explain("Every 1–6 word window of the question is looked up as-is (lower-cased). Most won't\n"
        "match anything; the index lookup is a dictionary hit, so trying them all is cheap.")

# ---------------------------------------------------------------------------
header("7.3  Walkthroughs: which columns light up, and why", "★ = content column, ☆ = join-only")
walk_ids = [qid]
for needle in ["Lewis Hamilton", "San Marino", "Marvel"]:
    hit = labels[labels.question.str.contains(needle, case=False)]
    if len(hit):
        walk_ids.append(int(hit.index[0]))
for wid in dict.fromkeys(walk_ids):
    q = labels.loc[wid]
    if q.db_id not in values:
        continue
    console.print(Panel(f"[bold yellow]Q{wid}:[/bold yellow] {q.question}\n[bold cyan]evidence:[/bold cyan] "
                        f"{q.evidence or '(none)'}", expand=False))
    print_sql(q.SQL)
    m = match_question(q.question, q.evidence, values[q.db_id], indexes[q.db_id])
    strong = {k: v for k, v in m.items()
              if v["val_q_exact"] or v["val_quoted"] or v["val_ev_exact"] or v["num_exact"] or v["year_in_dates"]}
    rows = [{"column": f"{k[0]}.{k[1]}", "gold?": gold_mark(q, k),
             "features": ", ".join(f"{a}={b:g}" for a, b in v.items() if a != "_why" and b),
             "why": "; ".join(dict.fromkeys(v["_why"]))[:70]}
            for k, v in sorted(strong.items(), key=lambda kv: (-kv[1]["val_q_spec"] - kv[1]["val_quoted"]
                                                                  - kv[1]["val_ev_exact"] - kv[1]["num_spec"],
                                                                  -kv[1]["val_q_words"]))]
    missed = [g for g in q.gold_content_columns if tuple(g.split(".", 1)) not in strong]
    print_df(pd.DataFrame(rows), f"columns with a value match ({len(rows)}); in-range-only matches hidden",
             max_rows=12, max_width=70, highlight_col="gold?")
    console.print(f"[dim]content columns with no value match (BM25's job): {missed}[/dim]\n")
explain("Specificity matters: 'east bohemia' exists in ONE column (spec = 1.0), while a common\n"
        "word may exist in several. Same for numbers: '2' is a value of dozens of id columns\n"
        "(num_spec ≈ 0.02), '2006' of only a few. The model will learn to trust specific,\n"
        "multi-word, quoted matches more than single common words or small numbers.")

# ---------------------------------------------------------------------------
header("7.4  Computing value features for every (question, column) row")
t0 = time.time()
feat_names = ["val_q_exact", "val_q_words", "val_q_spec", "val_q_n", "val_ev_exact", "val_quoted",
              "num_exact", "num_spec", "num_in_range", "year_in_dates"]
prof_names = ["col_log_distinct", "col_is_numeric", "col_is_long_text", "col_truncated"]
cand["_key"] = list(zip(cand["table"].str.lower(), cand["column"].str.lower()))
out = {f: np.zeros(len(cand)) for f in feat_names + prof_names}
for qid_, idx in cand.groupby("question_id").indices.items():
    q = labels.loc[qid_]
    if q.db_id not in values:
        continue
    m = match_question(q.question, q.evidence, values[q.db_id], indexes[q.db_id])
    dbv = values[q.db_id]
    for i in idx:
        key = cand["_key"].iat[i]
        if key in m:
            for f in feat_names:
                out[f][i] = m[key][f]
        prof = column_profile(dbv.get(key))
        for f in prof_names:
            out[f][i] = prof[f]
for f in feat_names + prof_names:
    cand[f] = out[f]
console.print(f"computed {len(feat_names) + len(prof_names)} features for {len(cand):,} rows "
              f"in {time.time() - t0:.1f}s")
missing_dbs = sorted(set(cand.db_id) - set(values))
if missing_dbs:
    console.print(f"[yellow]⚠ no SQLite file for {missing_dbs}: their rows have value features = 0[/yellow]")

# ---------------------------------------------------------------------------
header("7.5  Does each feature fire more on needed columns?",
       "Share of rows where the feature is non-zero, by label. 'lift' = content rate ÷ unused rate.")
rows = []
for f in feat_names:
    r0, r1, r2 = [(cand.loc[cand.label_graded == g, f] > 0).mean() for g in (0, 1, 2)]
    rows.append({"feature": f, "unused (0)": f"{r0:.2%}", "join-only (1)": f"{r1:.2%}",
                 "content (2)": f"{r2:.2%}", "lift": f"{r2 / r0:.0f}×" if r0 > 0 else "∞"})
print_df(pd.DataFrame(rows), "how often each feature fires")

fig, ax = plt.subplots(figsize=(10, 4))
xs = np.arange(len(feat_names))
for j, (g, nm, c) in enumerate([(0, "unused", "#B3B3B3"), (1, "join-only", "#EF9F27"), (2, "content", "#1D9E75")]):
    ax.bar(xs + (j - 1) * 0.27, [(cand.loc[cand.label_graded == g, f] > 0).mean() * 100 for f in feat_names],
           width=0.27, color=c, label=nm)
ax.set_xticks(xs)
ax.set_xticklabels(feat_names, rotation=30, ha="right")
ax.set_ylabel("% of rows where it fires")
ax.set_title("Value features fire far more often on content columns")
ax.legend()
save_fig(fig, f"07_value_feature_rates_{args.tag}")
explain("High lift = strong signal. num_in_range usually has LOW lift (many numeric columns\n"
        "span any small number), which is why we keep it separate from num_exact: the model\n"
        "can learn to mostly ignore it.")

# ---------------------------------------------------------------------------
bm25_path = config.TABLE_DIR / f"feat_bm25_{args.tag}.parquet"
cand["val_any"] = ((cand.val_q_exact > 0) | (cand.val_ev_exact > 0) | (cand.val_quoted > 0)
                   | (cand.num_exact > 0) | (cand.year_in_dates > 0)).astype(int)
if bm25_path.exists():
    cand = cand.merge(pd.read_parquet(bm25_path)[["question_id", "table", "column", "bm25_qe"]],
                      on=["question_id", "table", "column"], how="left")
    header("7.6  Do value matches cover BM25's blind spot?")
    cont = cand[cand.label_graded == 2]
    blind = cont[cont.bm25_qe == 0]
    both = pd.DataFrame([
        {"content columns": "all", "count": len(cont),
         "with a value match": f"{cont.val_any.mean():.0%}"},
        {"content columns": "BM25 = 0 (blind spot)", "count": len(blind),
         "with a value match": f"{blind.val_any.mean():.0%}"},
        {"content columns": "no signal from EITHER", "count": int(((cont.bm25_qe == 0) & (cont.val_any == 0)).sum()),
         "with a value match": "-"},
    ])
    print_df(both, "content gold columns")

    # Illustration only: BM25 ranking, but value-matched columns jump to the top.
    # (Hand-made rule, not tuned. The trained model will learn real weights.)
    ks = [1, 3, 5, 10, 15, 20, 30, 40, 60]
    cand["score_bm25_plus_values"] = cand.bm25_qe + 100 * (
        (cand.val_q_exact * cand.val_q_spec >= 0.5) | (cand.val_quoted > 0) | (cand.val_ev_exact > 0)).astype(int)
    cand["score_random"] = 0.0
    curves, summary = {}, []
    for nm, col in [("random", "score_random"), ("bm25_qe", "bm25_qe"),
                    ("bm25_qe + value matches first", "score_bm25_plus_values")]:
        tab, need = evaluate_ranking(cand, col, ks, gold="content", seed=config.SEED)
        curves[nm] = tab
        t = tab.set_index("k")
        summary.append({"ranker": nm, "FullCov@5": t.loc[5, "FullCov@k"], "FullCov@10": t.loc[10, "FullCov@k"],
                        "FullCov@20": t.loc[20, "FullCov@k"], "median k (all content)": int(need.median())})
    print_df(pd.DataFrame(summary), "illustration: does adding value matches to BM25 help? (content columns)")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for (nm, tab), (c, ls) in zip(curves.items(), [("#B3B3B3", ":"), ("#534AB7", "-"), ("#1D9E75", "-")]):
        ax.plot(tab.k, tab["FullCov@k"], ls, marker="o", ms=3, color=c, label=nm)
    ax.set_xlabel("k = columns shown to the LLM")
    ax.set_ylabel("FullCov@k (content columns)")
    ax.set_ylim(0, 1.02)
    ax.set_title("BM25 alone vs BM25 with value matches pushed to the top")
    ax.legend()
    save_fig(fig, f"07_bm25_plus_values_{args.tag}")
    explain("This hand-made rule (value-matched columns first, then BM25 order) is only an\n"
            "illustration that the two signals are complementary. The LightGBM ranker will learn\n"
            "how much to trust each feature from the training questions instead.")
else:
    console.print("[dim](run 06_features_bm25.py to see the comparison with BM25)[/dim]")

# ---------------------------------------------------------------------------
header("7.7  Noise: phrases that match values in columns the SQL does NOT use")
noise = {}
for qid_, g in cand[(cand.label_graded == 0) & (cand.val_q_exact > 0)].groupby("question_id"):
    q = labels.loc[qid_]
    m = match_question(q.question, q.evidence, values[q.db_id], indexes[q.db_id])
    for _, r in g.iterrows():
        for why in dict.fromkeys(m[r["_key"]]["_why"]):
            if why.startswith("q: "):
                noise[why[3:]] = noise.get(why[3:], 0) + 1
top_noise = sorted(noise.items(), key=lambda kv: -kv[1])[:15]
print_df(pd.DataFrame(top_noise, columns=["phrase", "false matches"]),
         "most common phrases matching values in UNUSED columns")
explain("Common words that happen to be values somewhere ('name', 'male', 'type'...) create\n"
        "false matches. Specificity and phrase length help the model tell these apart from\n"
        "real entity mentions like 'lewis hamilton'.")

# ---------------------------------------------------------------------------
out_path = config.TABLE_DIR / f"feat_values_{args.tag}.parquet"
cand[["question_id", "table", "column"] + feat_names + prof_names].to_parquet(out_path, index=False)
console.print(f"\n[bold green]✅ saved {len(feat_names) + len(prof_names)} value features → "
              f"{out_path.relative_to(config.ROOT)}[/bold green]")
