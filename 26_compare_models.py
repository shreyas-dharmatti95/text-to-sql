"""
STEP 26 — Models × datasets × schema conditions in one place: accuracy, tokens and real cost.

Reads every scored file steps 17–18 wrote for real LLMs (test providers are skipped):
    BIRD test      scored_<model>_dev_test.parquet      (1,341 questions, 9 databases)

Within a dataset every model is compared on the SAME questions (those every model answered under
every condition), so differences are paired. Cost = list price × the tokens each call actually
used, output including the hidden reasoning tokens of reasoning models.

    26.1  the grid: EX, tokens and USD per 1,000 questions
    26.2  model vs model at each condition (paired)
    26.3  the accuracy–cost picture

Run:  python 26_compare_models.py
Out:  outputs/data/model_comparison.csv, outputs/figures/26_accuracy_vs_cost.png
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import config
from common import console, explain, header, print_df, save_fig, seed_everything
from llm_client import MODEL_PRICES, TEST_PROVIDERS

seed_everything()
B = 5000
rng = np.random.default_rng(config.SEED)
DATASETS = {"BIRD test": "_dev_test"}
MAIN = ["full", "ours", "ours_plus", "bm25"]
MARK = {"full": "s", "ours": "o", "ours_plus": "^", "bm25": "D"}


def price(tag: str) -> tuple[float, float]:
    for name, p in MODEL_PRICES.items():
        if name in tag:
            return p
    return (np.nan, np.nan)


frames = []
for ds, suffix in DATASETS.items():
    for f in sorted(config.TABLE_DIR.glob(f"scored_*{suffix}.parquet")):
        tag = re.sub(rf"^scored_|{suffix}$", "", f.stem)
        if any(tag.startswith(t) for t in TEST_PROVIDERS) or (suffix == "_dev_test" and "noev" in f.stem):
            continue
        S = pd.read_parquet(f)
        if "repeat" in S:
            S = S[S.repeat == 0]
        S = S[S.scored & S.condition.isin(MAIN)].copy()
        S["dataset"], S["model"] = ds, tag
        frames.append(S[["dataset", "model", "question_id", "condition", "correct", "prompt_tokens", "completion_tokens"]])
if not frames:
    console.print("[red]No scored files from real models yet. Run 17–18 (BIRD) or 25 (external) first.[/red]")
    raise SystemExit(1)
A = pd.concat(frames, ignore_index=True)
A["correct"] = A.correct.astype(float)

# ---------------------------------------------------------------------------
header("26.1  The grid: accuracy, tokens and cost")
rows = []
for ds, D in A.groupby("dataset", sort=False):
    conds = [c for c in MAIN if c in set(D.condition)]
    per = D.groupby(["question_id", "model"]).condition.nunique()
    nmod = D.model.nunique()
    full_q = per[per == len(conds)].reset_index().groupby("question_id").model.nunique()
    keep = full_q[full_q == nmod].index
    D = D[D.question_id.isin(keep)]
    for (m, c), g in D.groupby(["model", "condition"]):
        x = g.correct.to_numpy()
        boot = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
        p_in, p_out = price(m)
        usd = (g.prompt_tokens.mean() * p_in + g.completion_tokens.mean() * p_out) * 1000 / 1e6
        rows.append({"dataset": ds, "model": m, "condition": c, "questions": len(g), "EX": x.mean(),
                     "lo": np.quantile(boot, .025), "hi": np.quantile(boot, .975),
                     "prompt_tokens": g.prompt_tokens.mean(), "output_tokens": g.completion_tokens.mean(), "usd_per_1000": usd})
R = pd.DataFrame(rows)
R["condition"] = pd.Categorical(R.condition, MAIN)
R = R.sort_values(["dataset", "model", "condition"])
show = R.assign(**{"EX %": (R.EX * 100).round(1), "95% CI": [f"{a * 100:.1f}–{b * 100:.1f}" for a, b in zip(R.lo, R.hi)],
                   "prompt tok": R.prompt_tokens.round(0), "output tok": R.output_tokens.round(0),
                   "USD / 1k q": R.usd_per_1000.round(3)})
print_df(show[["dataset", "model", "condition", "questions", "EX %", "95% CI", "prompt tok", "output tok", "USD / 1k q"]],
         "same questions for every model within a dataset", max_rows=60)
explain("Output tokens include hidden reasoning tokens (billed as output). Cost uses list prices from\n"
        "llm_client.MODEL_PRICES and the tokens each call actually used.")

# ---------------------------------------------------------------------------
header("26.2  Model vs model at each condition (paired, same questions)")
models = sorted(A.model.unique())
rows = []
if len(models) >= 2:
    base = next((m for m in models if "gpt-4.1-mini" in m), models[0])
    for ds, D in A.groupby("dataset", sort=False):
        for c in [c for c in MAIN if c in set(D.condition)]:
            W = D[D.condition == c].pivot_table(index="question_id", columns="model", values="correct").dropna()
            for m in [m for m in W.columns if m != base]:
                d = (W[m] - W[base]).to_numpy()
                boot = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
                up, down = int(((W[m] == 1) & (W[base] == 0)).sum()), int(((W[m] == 0) & (W[base] == 1)).sum())
                rows.append({"dataset": ds, "condition": c, "comparison": f"{m} − {base}", "questions": len(W),
                             "Δ EX (points)": f"{d.mean() * 100:+.1f}",
                             "95% CI": f"{np.quantile(boot, .025) * 100:+.1f} to {np.quantile(boot, .975) * 100:+.1f}",
                             "better / worse": f"{up} / {down}",
                             "McNemar p": f"{binomtest(up, up + down).pvalue:.3f}" if up + down else "1"})
    print_df(pd.DataFrame(rows), "positive = the newer model is more accurate", max_width=45)
else:
    console.print("[yellow]Only one model so far: run another to compare.[/yellow]")

# ---------------------------------------------------------------------------
header("26.3  The accuracy–cost picture")
dss = list(R.dataset.unique())
fig, axes = plt.subplots(1, len(dss), figsize=(5.2 * len(dss), 4.4), squeeze=False)
palette = ["#534AB7", "#D85A30", "#1D9E75", "#888780"]
for ax, ds in zip(axes[0], dss):
    for i, m in enumerate(models):
        g = R[(R.dataset == ds) & (R.model == m)]
        for r in g.itertuples():
            ax.errorbar(r.usd_per_1000, r.EX * 100, yerr=[[r.EX * 100 - r.lo * 100], [r.hi * 100 - r.EX * 100]],
                        fmt=MARK.get(r.condition, "o"), color=palette[i % 4], capsize=3, ms=7,
                        label=m if r.condition == "full" else None)
            ax.annotate(r.condition, (r.usd_per_1000, r.EX * 100), textcoords="offset points", xytext=(5, 4),
                        fontsize=7, color=palette[i % 4])
    ax.set_xscale("log")
    ax.set_title(ds)
    ax.set_xlabel("USD per 1,000 questions (log)")
axes[0][0].set_ylabel("execution accuracy (%)")
axes[0][0].legend(fontsize=8, loc="lower right")
save_fig(fig, "26_accuracy_vs_cost")
explain("Up and left is better. Within a colour, the markers show what schema pruning buys;\n"
        "between colours at the same marker, what the model buys.")

out = config.TABLE_DIR / "model_comparison.csv"
R.to_csv(out, index=False)
console.print(f"\n[bold green]✅ {len(R)} rows → {out.relative_to(config.ROOT)}[/bold green]")
