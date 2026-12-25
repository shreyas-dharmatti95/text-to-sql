"""
STEP 19 — Does schema selection help the LLM? The level-2 analysis.

Every test question was answered under 5 schema conditions by the same LLM, so every comparison is
PAIRED: same question, only the schema differs. That gives the same tools as level 1:
    · execution accuracy (EX) with 95% intervals from a bootstrap over DATABASES (9 of them)
    · McNemar's exact test on the questions where two conditions disagree

The key idea is the split on coverage. A smaller schema does two opposite things:
    when it holds every gold column  → less noise; the LLM may do BETTER than with the full schema
    when it misses one               → the LLM can (almost) never be right
so for a pruned condition
    EX = P(covered) × EX | covered  +  P(missed) × EX | missed
and the questions it covers can be compared, one by one, with the FULL schema's answers to the
same questions. That isolates "does pruning help when nothing is missing?" from "what do misses cost?".

    19.1  EX per condition
    19.2  paired comparisons (the headline questions)
    19.3  the coverage split: benefit when covered, cost when missed
    19.4  by question difficulty
    19.5  by database
    19.6  how answers fail, per condition
    19.7  accuracy against prompt size (and cost)
    19.8  noise: how much answers move between identical calls (needs --set noise in 17 and 18)

Run:  python 19_analysis.py --provider azure                (after 17 and 18 with --set test)
      python 19_analysis.py --provider gold-if-covered      (pipeline check)
Out:  outputs/data/analysis_<model tag>_<tag>.csv, outputs/figures/19_*.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import config
from common import console, explain, header, parse_args, print_df, save_fig, seed_everything
from llm_client import get_provider

CONDITIONS = ["full", "ours", "ours_plus", "bm25", "oracle"]
COLORS = {"full": "#888780", "ours": "#1D9E75", "ours_plus": "#5DCAA5", "bm25": "#534AB7", "oracle": "#D85A30"}
PAIRS = [("ours", "full", "does our schema beat the full schema?"),
         ("ours", "bm25", "same coverage, fewer columns: do fewer columns help?"),
         ("ours_plus", "ours", "5 more columns: does fewer misses pay?"),
         ("bm25", "full", "does BM25 selection beat the full schema?"),
         ("oracle", "full", "the most perfect selection could gain"),
         ("oracle", "ours", "what our misses and noise still cost")]
B = 5000


def _extra(p):
    p.add_argument("--provider", default="azure")
    p.add_argument("--model", default=None)


args = parse_args("Level-2 analysis", extra=_extra)
seed_everything()
TAG = args.tag
prov = get_provider(args.provider, args.model)
path = config.TABLE_DIR / f"scored_{prov.tag}_{TAG}_test.parquet"
if not path.exists():
    console.print(f"[red]Missing {path.name}. Run 17 and 18 with --set test first.[/red]")
    raise SystemExit(1)
S = pd.read_parquet(path)
P = pd.read_parquet(config.TABLE_DIR / f"prompts_{TAG}.parquet")[
    ["question_id", "condition", "covers_all_gold", "n_columns", "prompt_tokens_est", "difficulty"]]
S = S[(S.repeat == 0) & S.scored].merge(P, on=["question_id", "condition"])
conds = [c for c in CONDITIONS if c in set(S.condition)]
# keep questions scored under every condition, so every comparison is paired
complete = S.groupby("question_id").condition.nunique()
S = S[S.question_id.isin(complete[complete == len(conds)].index)]
S["correct"] = S.correct.astype(float)
W = S.pivot(index="question_id", columns="condition", values="correct")[conds]
db_of = S.drop_duplicates("question_id").set_index("question_id").db_id.reindex(W.index)
dbs = np.array(sorted(db_of.unique()))
rng = np.random.default_rng(config.SEED)
DB_PICKS = rng.integers(0, len(dbs), size=(B, len(dbs)))


def db_ci(x: pd.Series) -> tuple[float, float]:
    """95% interval of mean(x) when whole databases are resampled."""
    s = x.groupby(db_of.reindex(x.index)).agg(["sum", "size"]).reindex(dbs).fillna(0).to_numpy()
    boot = s[DB_PICKS, 0].sum(1) / np.maximum(s[DB_PICKS, 1].sum(1), 1)
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


tok_col = "prompt_tokens" if S.prompt_tokens.sum() > 0 else "prompt_tokens_est"
results = []

# ---------------------------------------------------------------------------
header(f"19.1  Execution accuracy per condition ({prov.tag}, {TAG})",
       f"{len(W):,} test questions from {len(dbs)} databases, each answered under all {len(conds)} conditions")
rows = []
for c in conds:
    lo, hi = db_ci(W[c])
    g = S[S.condition == c]
    rows.append({"condition": c, "EX %": round(W[c].mean() * 100, 1), "95% CI (databases)": f"{lo * 100:.1f} to {hi * 100:.1f}",
                 "schema covers gold %": round(g.covers_all_gold.mean() * 100, 1),
                 "avg columns": round(g.n_columns.mean(), 1), "avg prompt tokens": round(g[tok_col].mean())})
    results.append({"section": "EX", "condition": c, "EX": W[c].mean(), "lo": lo, "hi": hi,
                    "tokens": g[tok_col].mean(), "coverage": g.covers_all_gold.mean()})
print_df(pd.DataFrame(rows), "EX = share of questions whose SQL returns the gold rows")

if "exact" in S.columns:
    ex_exact = S.groupby("condition").exact.mean().reindex(conds).mul(100).round(1)
    console.print("EX with BIRD's exact comparison (no float rounding): "
                  + ", ".join(f"{c} {v}%" for c, v in ex_exact.items()))

# full dev: the 9 test databases + the 2 prompt-development databases (comparable with published BIRD dev numbers)
dev_path = config.TABLE_DIR / f"scored_{prov.tag}_{TAG}_promptdev.parquet"
if dev_path.exists():
    F = pd.concat([pd.read_parquet(path), pd.read_parquet(dev_path)])
    F = F[(F.repeat == 0) & F.scored]
    F["correct"] = F.correct.astype(float)
    full_dev = F.groupby("condition").correct.agg(["mean", "size"]).reindex(conds)
    console.print(f"[bold]Full BIRD dev ({int(full_dev['size'].max()):,} questions, 11 databases):[/bold] "
                  + ", ".join(f"{c} {m * 100:.1f}%" for c, m in full_dev["mean"].items())
                  + "\n[dim]comparable with published zero-shot BIRD dev numbers; the prompt was tuned on 193 of these "
                    "questions (12.6%), so this line is very slightly optimistic.[/dim]")
    for c in conds:
        results.append({"section": "full_dev", "condition": c, "EX": full_dev.loc[c, "mean"]})

# ---------------------------------------------------------------------------
header("19.2  Paired comparisons")
rows = []
for a, b, why in PAIRS:
    if a not in W or b not in W:
        continue
    d = W[a] - W[b]
    lo, hi = db_ci(d)
    q = d.to_numpy()[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    only_a, only_b = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    rows.append({"A vs B": f"{a} vs {b}", "question": why, "Δ EX (points)": f"{d.mean() * 100:+.1f}",
                 "95% CI databases": f"{lo * 100:+.1f} to {hi * 100:+.1f}",
                 "95% CI questions": f"{np.quantile(q, .025) * 100:+.1f} to {np.quantile(q, .975) * 100:+.1f}",
                 "only A right": only_a, "only B right": only_b, "McNemar p": f"{p:.2g}"})
    results.append({"section": "pair", "condition": f"{a}-{b}", "EX": d.mean(), "lo": lo, "hi": hi,
                    "only_a": only_a, "only_b": only_b, "p": p})
print_df(pd.DataFrame(rows), "A − B on the same questions", max_width=46)
explain("Read the database interval first: with 9 databases it is the honest one. A difference whose\n"
        "interval excludes 0 holds across databases, not just across questions of one big database.\n"
        "'only A right' vs 'only B right' are the questions that decide McNemar's test.")

# ---------------------------------------------------------------------------
header("19.3  The coverage split: benefit when covered, cost when missed")
rows, bars = [], []
for c in [c for c in ("ours", "ours_plus", "bm25") if c in W]:
    cov = S[S.condition == c].set_index("question_id").covers_all_gold.reindex(W.index).astype(bool)
    ex_cov, ex_miss = W.loc[cov, c].mean(), W.loc[~cov, c].mean() if (~cov).any() else np.nan
    d = W.loc[cov, c] - W.loc[cov, "full"]
    lo, hi = db_ci(d)
    rows.append({"condition": c, "P(covered) %": round(cov.mean() * 100, 1),
                 "EX | covered %": round(ex_cov * 100, 1), "full schema, same questions %": round(W.loc[cov, 'full'].mean() * 100, 1),
                 "benefit when covered (points)": f"{d.mean() * 100:+.1f} ({lo * 100:+.1f} to {hi * 100:+.1f})",
                 "EX | missed %": round(ex_miss * 100, 1), "full schema on the missed %": round(W.loc[~cov, 'full'].mean() * 100, 1),
                 "missed questions": int((~cov).sum())})
    bars.append((c, ex_cov, W.loc[cov, "full"].mean(), ex_miss, W.loc[~cov, "full"].mean()))
    results.append({"section": "split", "condition": c, "EX": ex_cov, "lo": lo, "hi": hi, "coverage": cov.mean(),
                    "ex_miss": ex_miss, "benefit": d.mean()})
print_df(pd.DataFrame(rows), "EX = P(covered) × EX|covered + P(missed) × EX|missed", max_width=34)
explain("'benefit when covered' compares the pruned prompt with the full prompt on exactly the\n"
        "questions where pruning lost nothing: positive = fewer columns make the LLM more accurate.\n"
        "'EX | missed' should be near 0; if it isn't, the LLM guessed the missing column, or the\n"
        "gold SQL's column wasn't the only way to answer.")
if bars:
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(bars))
    ax.bar(x - 0.3, [b[2] * 100 for b in bars], 0.2, color=COLORS["full"], label="full schema, covered questions")
    ax.bar(x - 0.1, [b[1] * 100 for b in bars], 0.2, color=[COLORS[b[0]] for b in bars], label="pruned schema, covered questions")
    ax.bar(x + 0.1, [b[4] * 100 for b in bars], 0.2, color=COLORS["full"], alpha=0.45, label="full schema, missed questions")
    ax.bar(x + 0.3, [b[3] * 100 for b in bars], 0.2, color=[COLORS[b[0]] for b in bars], alpha=0.45,
           label="pruned schema, missed questions")
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylabel("execution accuracy (%)")
    ax.set_title("Pruning: gain when nothing is missing vs loss when a gold column is missing")
    ax.legend(fontsize=8, ncol=2)
    save_fig(fig, f"19_coverage_split_{prov.tag}_{TAG}")

# ---------------------------------------------------------------------------
header("19.4  By difficulty")
diff = S.drop_duplicates("question_id").set_index("question_id").difficulty.reindex(W.index)
tab = W.groupby(diff).mean().mul(100).round(1)
tab.insert(0, "questions", W.groupby(diff).size())
print_df(tab.reset_index(), "EX % by BIRD difficulty label")

# ---------------------------------------------------------------------------
header("19.5  By database")
tab = W.groupby(db_of).mean().mul(100).round(1)
tab.insert(0, "questions", W.groupby(db_of).size())
tab = tab.sort_values("full")
print_df(tab.reset_index().rename(columns={"index": "db_id"}), "EX % per database")
fig, ax = plt.subplots(figsize=(9, 0.45 * len(tab) + 1.5))
for c in conds:
    ax.scatter(tab[c], range(len(tab)), color=COLORS[c], label=c, s=40, zorder=3)
ax.set_yticks(range(len(tab)))
ax.set_yticklabels(tab.index)
ax.set_xlabel("execution accuracy (%)")
ax.grid(axis="x", alpha=0.3)
ax.legend(fontsize=8, loc="lower right")
ax.set_title("EX per database and condition")
save_fig(fig, f"19_by_database_{prov.tag}_{TAG}")

# ---------------------------------------------------------------------------
header("19.6  How answers fail")
cat = pd.crosstab(S.condition, S.category, normalize="index").mul(100).reindex(conds)
order = [c for c in ["correct", "wrong_result", "empty_result", "unknown_column", "unknown_table", "ambiguous_column",
                     "syntax_error", "other_error", "timeout", "no_sql"] if c in cat.columns]
cat = cat[order]
print_df(cat.round(1).reset_index(), "% of answers")
fig, ax = plt.subplots(figsize=(9, 3.6))
left = np.zeros(len(cat))
palette = plt.get_cmap("tab10")
for i, c in enumerate(order):
    ax.barh(cat.index, cat[c], left=left, color="#1D9E75" if c == "correct" else palette(i), label=c)
    left += cat[c].to_numpy()
ax.set_xlabel("% of answers")
ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
ax.set_title("Outcome of each answer, per condition")
save_fig(fig, f"19_failures_{prov.tag}_{TAG}")

# ---------------------------------------------------------------------------
header("19.7  Accuracy against prompt size")
ex_rows = pd.DataFrame([r for r in results if r["section"] == "EX"])
fig, ax = plt.subplots(figsize=(8, 4.5))
for r in ex_rows.itertuples():
    ax.errorbar(r.tokens, r.EX * 100, yerr=[[r.EX * 100 - r.lo * 100], [r.hi * 100 - r.EX * 100]], fmt="o",
                color=COLORS[r.condition], capsize=4, ms=8)
    ax.annotate(r.condition, (r.tokens, r.EX * 100), textcoords="offset points", xytext=(8, 6), fontsize=9,
                color=COLORS[r.condition])
ax.set_xscale("log")
ax.set_xlabel("average prompt tokens (log scale)")
ax.set_ylabel("execution accuracy (%)")
ax.set_title("What each point of accuracy costs in prompt size (95% CI by database)")
save_fig(fig, f"19_accuracy_vs_tokens_{prov.tag}_{TAG}")
if prov.price_in:
    ex_rows["USD per 1,000 questions (input)"] = (ex_rows.tokens * 1000 / 1e6 * prov.price_in).round(3)
    out_tok = S.groupby("condition").completion_tokens.mean().reindex(ex_rows.condition).to_numpy()
    ex_rows["output tokens"] = out_tok.round(0)
    ex_rows["USD per 1,000 questions (total)"] = ((ex_rows.tokens * prov.price_in + out_tok * prov.price_out)
                                                  * 1000 / 1e6).round(3)
    ex_rows["tokens"] = ex_rows.tokens.round(0)
    print_df(ex_rows[["condition", "tokens", "output tokens", "USD per 1,000 questions (input)",
                      "USD per 1,000 questions (total)"]],
             "prompt cost (output includes hidden reasoning tokens for reasoning models)")
explain("Up and to the left is better: higher accuracy for a smaller prompt.")

# ---------------------------------------------------------------------------
noise_path = config.TABLE_DIR / f"scored_{prov.tag}_{TAG}_noise.parquet"
if noise_path.exists():
    header("19.8  Noise: the same call, repeated")
    N = pd.read_parquet(noise_path)
    N = N[N.scored]
    base = pd.read_parquet(path)
    base = base[(base.repeat == 0) & base.scored & base.question_id.isin(N.question_id.unique())
                & base.condition.isin(N.condition.unique())]
    A = pd.concat([base, N])
    A["correct"] = A.correct.astype(float)
    per = A.pivot_table(index=["question_id", "condition"], columns="repeat", values="correct")
    flips = (per.nunique(axis=1) > 1).groupby(level="condition").mean()
    ex_rep = per.groupby(level="condition").mean().mul(100).round(1)
    ex_rep["questions whose correctness changes (%)"] = (flips * 100).round(1)
    print_df(ex_rep.reset_index(), "EX % per repeat (repeat 0 = the main run)")
    spread = per.mean().std() * 100
    explain(f"Between identical runs EX moves by about {spread:.1f} points (sd across repeats). Differences in\n"
            "19.2 much smaller than that are within run-to-run noise.")
    results.append({"section": "noise", "condition": "all", "EX": spread / 100})
else:
    console.print("[dim]19.8 skipped: run 17 and 18 with --set noise to measure run-to-run noise.[/dim]")

out = config.TABLE_DIR / f"analysis_{prov.tag}_{TAG}.csv"
pd.DataFrame(results).to_csv(out, index=False)
console.print(f"\n[bold green]✅ saved → {out.relative_to(config.ROOT)}[/bold green]")
