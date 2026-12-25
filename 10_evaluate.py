"""
STEP 10 — Evaluate the trained ranker properly: is it really better, by how much, and where?

Uses the out-of-fold scores from step 9 (every question scored by a model that never saw
its database) and compares four rankers on exactly the same questions:

    random  ·  bm25_qe (best single feature)  ·  pointwise classifier  ·  LambdaRank

    10.1  headline metrics + coverage curves
    10.2  how many columns must we show? (smallest k reaching 90% / 95% coverage)
    10.3  paired bootstrap confidence intervals (resampling questions, and resampling databases)
    10.4  McNemar's exact test (per question: fully covered or not)
    10.5  per-database results
    10.6  questions the model fixed, and questions it broke
    10.7  table-level coverage

Run:  python 10_evaluate.py             (needs step 9)
      python 10_evaluate.py --k 10      (the k used for the significance tests)
      python 10_evaluate.py --no-evidence   (evaluates the model trained with 09 --no-evidence)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import config
from common import (console, evaluate_ranking, explain, header, ndcg_at_k, parse_args, print_df,
                    save_fig, seed_everything)

args = parse_args("Evaluate the schema ranker",
                  extra=lambda p: p.add_argument("--k", type=int, default=10,
                                                 help="k for the significance tests"))
seed_everything()
K = args.k
oof_path = config.TABLE_DIR / f"oof_scores_{args.tag}.parquet"
if not oof_path.exists():
    console.print(f"[red]Missing {oof_path}. Run 09_train_ranker.py first.[/red]")
    raise SystemExit(1)
df = pd.read_parquet(oof_path)
df["score_random"] = 0.0
labels = pd.read_parquet(config.TABLE_DIR / f"labels_{args.split}.parquet").set_index("question_id")
RANKERS = {"random": "score_random", "bm25_qe": "bm25_qe",
           "pointwise": "score_pointwise", "LambdaRank": "score_lambdarank"}
COLORS = {"random": "#B3B3B3", "bm25_qe": "#534AB7", "pointwise": "#EF9F27", "LambdaRank": "#1D9E75"}
ks = [1, 3, 5, 8, 10, 15, 20, 30, 40, 60]

# per-question "k needed" for every ranker: the rank of the worst-ranked gold column
need = {}
for nm, col in RANKERS.items():
    _, need[(nm, "content")] = evaluate_ranking(df, col, ks, gold="content", seed=config.SEED)
    _, need[(nm, "any")] = evaluate_ranking(df, col, ks, gold="any", seed=config.SEED)

# ---------------------------------------------------------------------------
header("10.1  Headline numbers (out-of-fold, all questions)")
rows = []
for nm, col in RANKERS.items():
    nc, na = need[(nm, "content")], need[(nm, "any")]
    con = evaluate_ranking(df, col, [K], gold="content", seed=config.SEED)[0].iloc[0]
    rows.append({"ranker": nm, "NDCG@10": round(ndcg_at_k(df, col, 10), 3),
                 f"Recall@{K}": con["Recall@k"],
                 f"FullCov@{K} content": round((nc <= K).mean(), 3),
                 f"FullCov@{K} all gold": round((na <= K).mean(), 3),
                 "median k content": int(nc.median()), "median k all": int(na.median()),
                 "90th pct k content": int(nc.quantile(0.9))})
headline = pd.DataFrame(rows)
print_df(headline, f"{df.question_id.nunique():,} questions, {df.db_id.nunique()} databases")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for ax, gold, title in [(axes[0], "content", "content columns"), (axes[1], "any", "all gold (incl. join keys)")]:
    for nm in RANKERS:
        n = need[(nm, gold)]
        ax.plot(ks, [(n <= k).mean() for k in ks], "-o", ms=3, color=COLORS[nm], label=nm)
    ax.set_title(f"FullCov@k: {title}")
    ax.set_xlabel("k = columns shown")
    ax.axvline(K, color="#ccc", ls=":", lw=1)
axes[0].set_ylabel("share of questions fully covered")
axes[0].legend()
axes[0].set_ylim(0, 1.02)
save_fig(fig, f"10_coverage_curves_{args.tag}")
explain("Left: the ranker's own job (content columns). Right: everything the SQL needs,\n"
        "including join keys, before any foreign-key fill. The gap between LambdaRank and\n"
        "bm25_qe is biggest on the right: table context finds the join keys.")

# ---------------------------------------------------------------------------
header("10.2  How many columns do we need to show?",
       "Smallest k at which each ranker fully covers 80% / 90% / 95% of questions.")
rows = []
for nm in RANKERS:
    r = {"ranker": nm}
    for gold in ("content", "any"):
        n = need[(nm, gold)]
        for target in (0.8, 0.9, 0.95):
            r[f"{'content' if gold == 'content' else 'all'} {int(target * 100)}%"] = int(np.ceil(n.quantile(target)))
    rows.append(r)
print_df(pd.DataFrame(rows), "k needed for a target coverage (lower = better)")
explain("This is the practical question for the LLM prompt: with LambdaRank, showing this many\n"
        "columns covers that share of questions completely. A typical database here has ~76 columns.")

# ---------------------------------------------------------------------------
header(f"10.3  Is the improvement real? Paired bootstrap on FullCov@{K} (content)",
       "Each question is scored by both rankers, so we resample questions (or databases) and recompute the difference.")
B = 5000
rng = np.random.default_rng(config.SEED)
qids = need[("LambdaRank", "content")].index.to_numpy()
db_of = labels.loc[qids, "db_id"].to_numpy()
cov = {nm: (need[(nm, "content")].loc[qids] <= K).to_numpy().astype(float) for nm in RANKERS}

boot_rows, boot_samples = [], {}
for a, b in [("LambdaRank", "bm25_qe"), ("LambdaRank", "pointwise"), ("pointwise", "bm25_qe")]:
    diff = cov[a] - cov[b]
    # (1) resample questions
    idx = rng.integers(0, len(diff), size=(B, len(diff)))
    q_boot = diff[idx].mean(axis=1)
    # (2) resample whole databases (questions from one database are not independent)
    dbs = np.unique(db_of)
    per_db_sum = pd.Series(diff).groupby(db_of).sum().reindex(dbs).to_numpy()
    per_db_n = pd.Series(diff).groupby(db_of).size().reindex(dbs).to_numpy()
    pick = rng.integers(0, len(dbs), size=(B, len(dbs)))
    d_boot = per_db_sum[pick].sum(axis=1) / per_db_n[pick].sum(axis=1)
    boot_samples[f"{a} − {b}"] = (q_boot, d_boot)
    boot_rows.append({"comparison": f"{a} − {b}", "observed diff": f"{diff.mean():+.3f}",
                      "95% CI (questions)": f"[{np.quantile(q_boot, .025):+.3f}, {np.quantile(q_boot, .975):+.3f}]",
                      "95% CI (databases)": f"[{np.quantile(d_boot, .025):+.3f}, {np.quantile(d_boot, .975):+.3f}]",
                      "share of DB-boots > 0": f"{(d_boot > 0).mean():.0%}"})
print_df(pd.DataFrame(boot_rows), f"difference in FullCov@{K} (content), {B:,} bootstrap resamples")

fig, ax = plt.subplots(figsize=(8, 4))
q_boot, d_boot = boot_samples["LambdaRank − bm25_qe"]
ax.hist(q_boot, bins=50, alpha=0.6, color="#1D9E75", label="resampling questions")
ax.hist(d_boot, bins=50, alpha=0.5, color="#534AB7", label="resampling databases")
ax.axvline(0, color="black", lw=1)
ax.set_xlabel(f"FullCov@{K} difference (LambdaRank − bm25_qe)")
ax.set_title("Bootstrap distribution of the improvement")
ax.legend()
save_fig(fig, f"10_bootstrap_{args.tag}")
explain("Resampling QUESTIONS assumes questions are independent. They aren't fully: questions on\n"
        "the same database share a schema. Resampling whole DATABASES is the honest, wider interval.\n"
        "With only 11 databases it's wide; BIRD train (69 databases) will tighten it.")

# ---------------------------------------------------------------------------
header(f"10.4  McNemar's exact test: LambdaRank vs bm25_qe (FullCov@{K}, content)")
m, s = cov["LambdaRank"].astype(bool), cov["bm25_qe"].astype(bool)
both, only_m, only_s, neither = (m & s).sum(), (m & ~s).sum(), (~m & s).sum(), (~m & ~s).sum()
print_df(pd.DataFrame([
    {"": "bm25 covers", "model covers": int(both), "model misses": int(only_s)},
    {"": "bm25 misses", "model covers": int(only_m), "model misses": int(neither)},
]), "per-question outcomes (2×2)")
test = binomtest(int(only_m), int(only_m + only_s), 0.5)
console.print(f"discordant questions: model-only {only_m}, bm25-only {only_s}  →  exact p-value = "
              f"[bold]{test.pvalue:.2e}[/bold]")
explain("Only questions where the two rankers DISAGREE carry information. If the model were no\n"
        "better, each disagreement would be a coin flip. A tiny p-value means 'model-only' wins far\n"
        "outnumber 'bm25-only' wins. (Like the question bootstrap, it treats questions as independent.)")

# ---------------------------------------------------------------------------
header(f"10.5  Per database (FullCov@{K}, content)")
per = pd.DataFrame({"db_id": db_of, "bm25_qe": cov["bm25_qe"], "pointwise": cov["pointwise"],
                    "LambdaRank": cov["LambdaRank"]}).groupby("db_id").agg(
    questions=("bm25_qe", "size"), bm25_qe=("bm25_qe", "mean"), pointwise=("pointwise", "mean"),
    LambdaRank=("LambdaRank", "mean")).round(3)
per["gain"] = (per.LambdaRank - per.bm25_qe).round(3)
per = per.sort_values("gain", ascending=False).reset_index()
print_df(per, "every database is fully held out in exactly one fold")
console.print(f"LambdaRank beats bm25_qe on [bold]{(per.gain > 0).sum()} of {len(per)}[/bold] databases")
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(per))
ax.bar(x - 0.2, per.bm25_qe, width=0.4, color=COLORS["bm25_qe"], label="bm25_qe")
ax.bar(x + 0.2, per.LambdaRank, width=0.4, color=COLORS["LambdaRank"], label="LambdaRank")
ax.set_xticks(x)
ax.set_xticklabels(per.db_id, rotation=35, ha="right", fontsize=8)
ax.set_ylabel(f"FullCov@{K} (content)")
ax.set_ylim(0, 1.05)
ax.set_title("Per-database coverage")
ax.legend()
save_fig(fig, f"10_per_database_{args.tag}")

# ---------------------------------------------------------------------------
header(f"10.6  Questions the model fixed, and questions it broke (at k = {K})")
gr = df.copy()
for nm in ("bm25_qe", "LambdaRank"):
    gr[f"rank_{nm}"] = gr.groupby("question_id")[RANKERS[nm]].rank(ascending=False, method="first")


def worst_gold(qid_, nm):
    g = gr[(gr.question_id == qid_) & (gr.label_graded == 2)]
    r = g.loc[g[f"rank_{nm}"].idxmax()]
    return f"{r.table}.{r.column}", int(r[f"rank_{nm}"])


for title, mask in [("FIXED: bm25 missed, model covers", ~s & m), ("BROKEN: bm25 covered, model misses", s & ~m)]:
    sample = pd.Series(qids[mask]).sample(min(6, mask.sum()), random_state=1) if mask.sum() else []
    rows = []
    for qid_ in sample:
        col_b, rb = worst_gold(qid_, "bm25_qe")
        col_m, rm = worst_gold(qid_, "LambdaRank")
        rows.append({"qid": qid_, "question": labels.loc[qid_, "question"][:55],
                     "hardest gold column": col_b if rb >= rm else col_m,
                     "bm25 rank": rb, "model rank": rm})
    print_df(pd.DataFrame(rows), f"{title} ({int(mask.sum())} questions; examples)", max_width=58)
explain("'hardest gold column' is the needed column ranked worst. Fixed questions are often join\n"
        "keys or value-matched columns; broken ones are worth reading for the error analysis.")

# ---------------------------------------------------------------------------
header("10.7  Table-level coverage (a table's score = its best column's score)")
tk = [1, 2, 3, 4, 5]
rows = []
for nm, col in RANKERS.items():
    t = df.groupby(["question_id", "table"]).agg(score=(col, "max"), table_label=("table_label", "max")).reset_index()
    t["label_graded"] = t.table_label * 2
    tab, nt = evaluate_ranking(t, "score", tk, gold="content", seed=config.SEED)
    rows.append({"ranker": nm, **{f"TableCov@{k}": tab.set_index("k").loc[k, "FullCov@k"] for k in tk},
                 "median tables needed": int(nt.median())})
print_df(pd.DataFrame(rows), "all gold tables within the top-k tables")
explain("If the right tables are found, the foreign-key fill (next) can add the join keys between\n"
        "them deterministically, so table coverage bounds what the final schema can achieve.")

# ---------------------------------------------------------------------------
out = config.TABLE_DIR / f"eval_summary_{args.tag}.csv"
headline.to_csv(out, index=False)
console.print(f"\n[bold green]✅ saved headline table → {out.relative_to(config.ROOT)}[/bold green]")
