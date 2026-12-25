"""
STEP 12 — How much do results move with the model's own randomness?

Training uses randomness (bagging: each tree sees 80% of rows; feature_fraction: 80% of
features). With deterministic=True, one seed always gives the same model, but a DIFFERENT seed
gives a slightly different one. Re-training with several seeds tells us:

    • the noise level: differences smaller than this are not real (e.g. your Mac vs the cloud run)
    • whether averaging the seeds' scores (a "seed ensemble") gives a small, free improvement

Only the model's seed changes; the folds and the early-stopping split stay fixed.

Run:  python 12_seed_stability.py              (~1–2 minutes; --seeds 3 for a quicker check)
Out:  outputs/data/seed_scores_<tag>.parquet,  seed_summary_<tag>.csv
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from common import (console, evaluate_ranking, explain, header, load_training_table, ndcg_at_k,
                    parse_args, print_df, save_fig, seed_everything)
from ranker import cv_train

args = parse_args("Seed stability of the ranker",
                  extra=lambda p: p.add_argument("--seeds", type=int, default=5, help="how many seeds"))
seed_everything()
K = 10
df, groups = load_training_table(args.split, args.tag)
features = [f for g in groups.values() for f in g]
seeds = [config.SEED + i for i in range(args.seeds)]


def metrics(col: str) -> dict:
    _, nc = evaluate_ranking(df, col, [K], gold="content", seed=config.SEED)
    _, na = evaluate_ranking(df, col, [K], gold="any", seed=config.SEED)
    return {"NDCG@10": ndcg_at_k(df, col, 10), f"FullCov@{K} content": float((nc <= K).mean()),
            f"FullCov@{K} all": float((na <= K).mean()), "k for 90% content": float(np.ceil(nc.quantile(0.9)))}


# ---------------------------------------------------------------------------
header(f"12.1  Training LambdaRank with {len(seeds)} different seeds")
rows = []
for s in seeds:
    t0 = time.time()
    df[f"seed_{s}"], *_ = cv_train(df, features, "lambdarank", params_override={"random_state": s})
    rows.append({"seed": s, **metrics(f"seed_{s}")})
    console.print(f"  ✓ seed {s}   {time.time() - t0:.0f}s")
per_seed = pd.DataFrame(rows)
print_df(per_seed.round(3), "one row per seed (same folds, same features)")

# ---------------------------------------------------------------------------
header("12.2  Noise level: mean ± standard deviation across seeds")
num = per_seed.drop(columns=["seed"])
summary = pd.DataFrame({"metric": num.columns, "mean": num.mean().round(3).values,
                        "std": num.std().round(4).values,
                        "min": num.min().round(3).values, "max": num.max().round(3).values})
print_df(summary, "spread caused only by the model's random seed")
sd = summary.set_index("metric").loc[f"FullCov@{K} content", "std"]
explain(f"FullCov@{K} moves by about ±{sd:.3f} just from the seed. So differences of that size\n"
        "(like 0.809 vs 0.814 between two machines) are noise, not real improvements.\n"
        "Compare: the model's gain over BM25 is ~0.15, i.e. dozens of times larger.")

# ---------------------------------------------------------------------------
header("12.3  Seed ensemble: average the seeds' scores")
# Standardise each seed's scores within a question before averaging, so no seed dominates
z = []
for s in seeds:
    g = df.groupby("question_id")[f"seed_{s}"]
    z.append((df[f"seed_{s}"] - g.transform("mean")) / g.transform("std").replace(0, 1))
df["ensemble"] = np.mean(z, axis=0)
ens = metrics("ensemble")
comp = pd.DataFrame([{"ranker": "bm25_qe", **metrics("bm25_qe")},
                     {"ranker": "single seed (mean)", **num.mean().to_dict()},
                     {"ranker": f"ensemble of {len(seeds)} seeds", **ens}]).round(3)
print_df(comp, "does averaging help?")
explain("Averaging several slightly different models usually smooths out their individual\n"
        "mistakes. If the ensemble beats the single-seed mean by more than the noise level,\n"
        "it's worth using; if not, a single model is simpler.")

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.scatter(per_seed.seed, per_seed[f"FullCov@{K} content"], color="#1D9E75", s=40, label="single seed")
ax.axhline(ens[f"FullCov@{K} content"], color="#534AB7", ls="--", label="seed ensemble")
ax.axhline(metrics("bm25_qe")[f"FullCov@{K} content"], color="#B3B3B3", ls=":", label="bm25_qe")
ax.set_xlabel("seed")
ax.set_ylabel(f"FullCov@{K} (content)")
ax.set_title("Seed-to-seed spread vs the gap to BM25")
ax.legend()
save_fig(fig, f"12_seed_stability_{args.tag}")

# ---------------------------------------------------------------------------
df[["question_id", "table", "column"] + [f"seed_{s}" for s in seeds] + ["ensemble"]].to_parquet(
    config.TABLE_DIR / f"seed_scores_{args.tag}.parquet", index=False)
summary.to_csv(config.TABLE_DIR / f"seed_summary_{args.tag}.csv", index=False)
console.print(f"\n[bold green]✅ saved → outputs/data/seed_scores_{args.tag}.parquet, "
              f"seed_summary_{args.tag}.csv[/bold green]")
