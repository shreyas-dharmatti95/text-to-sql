"""
STEP 11 — Ablations: what does each part of the system actually contribute?

Feature importance (step 9) shows what the trees USE, but correlated features share credit.
The honest question is: "what happens if this group is removed and the model is retrained?"
Each experiment below is trained with exactly the same cross-validation as step 9 (ranker.py).

    full              all 58 features
    − keys            without is_pk / is_fk
    − BM25            without the 13 word-overlap features
    − values          without the 14 value-matching features
    − table context   without the 15 table-context features
    − answer type     without the 14 answer-type features (step 08b)
    BM25 + keys only  just the word-overlap features (a learned BM25)
    no evidence       ALL features recomputed as if BIRD's evidence hints didn't exist
                      (feat_*_<split>_noev files from 06–08b --no-evidence; built automatically)

For each: NDCG@10, FullCov@10 (content / all gold), k needed for 90% coverage, and the change
vs the full model with paired bootstrap confidence intervals (by question and by database).

Run:  python 11_ablations.py             (needs steps 03–09; ~2–3 minutes)
Out:  outputs/data/ablation_results_<split>.csv, ablation_scores_<split>.parquet
"""
import subprocess
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from common import (console, evaluate_ranking, explain, header, load_training_table, ndcg_at_k,
                    parse_args, print_df, save_fig, seed_everything)
from ranker import cv_train

args = parse_args("Feature-group ablations and the no-evidence setting",
                  extra=lambda p: p.add_argument("--k", type=int, default=10, help="k for coverage"))
seed_everything()
K, B = args.k, 5000
keys = ["question_id", "table", "column"]

df, groups = load_training_table(args.split)
all_feats = [f for g in groups.values() for f in g]

# No-evidence features: build them with steps 06–08 if they don't exist yet
noev_tag = f"{args.split}_noev"
if not all((config.TABLE_DIR / f"feat_{g}_{noev_tag}.parquet").exists() for g in ("bm25", "values", "table", "answer")):
    header("11.0  Building no-evidence features (06, 07, 08, 08b with --no-evidence)")
    for script in ("06_features_bm25.py", "07_features_values.py", "08_features_table.py",
                   "08b_features_answer.py"):
        t0 = time.time()
        res = subprocess.run([sys.executable, script, "--split", args.split, "--no-evidence"],
                             cwd=config.ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            console.print(res.stdout[-2000:], res.stderr[-2000:])
            raise SystemExit(f"{script} --no-evidence failed")
        console.print(f"  ✓ {script} --no-evidence  ({time.time() - t0:.0f}s)")
df_noev, _ = load_training_table(args.split, noev_tag)
assert (df_noev[keys].values == df[keys].values).all(), "row order must match between variants"

# ---------------------------------------------------------------------------
EXPERIMENTS = [
    ("full", df, all_feats, "everything"),
    ("− keys", df, [f for f in all_feats if f not in groups["keys"]], "is_pk, is_fk"),
    ("− BM25", df, [f for f in all_feats if f not in groups["feat_bm25"]], "13 word-overlap features"),
    ("− values", df, [f for f in all_feats if f not in groups["feat_values"]], "14 value-matching features"),
    ("− table context", df, [f for f in all_feats if f not in groups["feat_table"]], "15 table-context features"),
    ("− answer type", df, [f for f in all_feats if f not in groups.get("feat_answer", [])],
     "14 answer-type features (08b)"),
    ("BM25 + keys only", df, groups["keys"] + groups["feat_bm25"], "values and table context"),
    ("no evidence", df_noev, all_feats, "the evidence hint (all features recomputed)"),
]
header("11.1  The experiments")
print_df(pd.DataFrame([{"experiment": n, "#features": len(f), "removed": r} for n, _, f, r in EXPERIMENTS]),
         "each one is retrained from scratch with the same 5-fold CV as step 9")
explain("Table-context features are partly BUILT from BM25 and value scores (e.g. tbl_max_bm25), so\n"
        "'− BM25' doesn't remove all word information: some survives inside the table features.\n"
        "That's fine; it tells us whether the raw BM25 columns add anything beyond that.")

# ---------------------------------------------------------------------------
header("11.2  Training")
scores = df[keys + ["db_id", "label_graded"]].copy()
for name, frame, feats, _ in EXPERIMENTS:
    t0 = time.time()
    scores[name], _, _, _ = cv_train(frame, feats, "lambdarank")
    console.print(f"  ✓ {name:18s} {len(feats):2d} features   {time.time() - t0:5.1f}s")
scores["bm25_qe (with evidence)"] = df.bm25_qe.values
scores["bm25_q (no evidence)"] = df_noev.bm25_qe.values          # without evidence, bm25_qe = question only

# ---------------------------------------------------------------------------
header(f"11.3  Results (out-of-fold, k = {K})")
need_c, need_a = {}, {}
for col in [n for n, *_ in EXPERIMENTS] + ["bm25_qe (with evidence)", "bm25_q (no evidence)"]:
    _, need_c[col] = evaluate_ranking(scores, col, [K], gold="content", seed=config.SEED)
    _, need_a[col] = evaluate_ranking(scores, col, [K], gold="any", seed=config.SEED)

qids = need_c["full"].index.to_numpy()
db_of = scores.drop_duplicates("question_id").set_index("question_id").loc[qids, "db_id"].to_numpy()
rng = np.random.default_rng(config.SEED)


def paired_ci(a: str, b: str):
    """Difference in FullCov@K (content) a − b, with bootstrap CIs by question and by database."""
    diff = (need_c[a].loc[qids] <= K).to_numpy(float) - (need_c[b].loc[qids] <= K).to_numpy(float)
    q_boot = diff[rng.integers(0, len(diff), size=(B, len(diff)))].mean(axis=1)
    dbs = np.unique(db_of)
    s = pd.Series(diff).groupby(db_of).sum().reindex(dbs).to_numpy()
    n = pd.Series(diff).groupby(db_of).size().reindex(dbs).to_numpy()
    pick = rng.integers(0, len(dbs), size=(B, len(dbs)))
    d_boot = s[pick].sum(axis=1) / n[pick].sum(axis=1)
    return diff.mean(), np.quantile(q_boot, [.025, .975]), np.quantile(d_boot, [.025, .975])


rows = []
for col in need_c:
    d, qci, dci = paired_ci(col, "full")
    rows.append({"experiment": col, "NDCG@10": round(ndcg_at_k(scores, col, 10), 3),
                 f"FullCov@{K} content": round(float((need_c[col] <= K).mean()), 3),
                 f"FullCov@{K} all": round(float((need_a[col] <= K).mean()), 3),
                 "k for 90% content": int(np.ceil(need_c[col].quantile(0.9))),
                 "Δ vs full": "—" if col == "full" else f"{d:+.3f}",
                 "95% CI (databases)": "—" if col == "full" else f"[{dci[0]:+.3f}, {dci[1]:+.3f}]",
                 "_d": d, "_lo": dci[0], "_hi": dci[1]})
res = pd.DataFrame(rows)
print_df(res.drop(columns=["_d", "_lo", "_hi"]), "Δ = change in FullCov@k (content) compared with the full model")
explain("Read the Δ column: a big negative Δ means that group carries information nothing else\n"
        "provides. A Δ near 0 (CI spanning 0) means the other features cover for it. Use the\n"
        "DATABASE interval: with 11 databases it's the honest (wide) one.")

plot = res[~res.experiment.isin(["full"])].copy()
fig, ax = plt.subplots(figsize=(9, 4.6))
y = np.arange(len(plot))
colors = ["#D85A30" if d < 0 else "#1D9E75" for d in plot._d]
ax.barh(y, plot._d, color=colors, alpha=0.85)
ax.errorbar(plot._d, y, xerr=[plot._d - plot._lo, plot._hi - plot._d], fmt="none", ecolor="black", capsize=3)
ax.set_yticks(y)
ax.set_yticklabels(plot.experiment)
ax.axvline(0, color="black", lw=1)
ax.invert_yaxis()
ax.set_xlabel(f"change in FullCov@{K} (content) vs full model  (95% CI, resampling databases)")
ax.set_title("What happens when each part is removed?")
save_fig(fig, f"11_ablations_{args.split}")

# ---------------------------------------------------------------------------
header("11.4  The realistic setting: no evidence hints",
       "BIRD gives a hint with every question; real users don't. How much of the gain survives?")
nev = pd.DataFrame([
    {"setting": "with evidence", "bm25 baseline": res.set_index("experiment").loc["bm25_qe (with evidence)", f"FullCov@{K} content"],
     "trained model": res.set_index("experiment").loc["full", f"FullCov@{K} content"]},
    {"setting": "no evidence", "bm25 baseline": res.set_index("experiment").loc["bm25_q (no evidence)", f"FullCov@{K} content"],
     "trained model": res.set_index("experiment").loc["no evidence", f"FullCov@{K} content"]},
])
nev["model − baseline"] = (nev["trained model"] - nev["bm25 baseline"]).round(3)
print_df(nev, f"FullCov@{K} (content)")
d, qci, dci = paired_ci("no evidence", "bm25_q (no evidence)")
console.print(f"no evidence: model − bm25_q = {d:+.3f}, 95% CI by database [{dci[0]:+.3f}, {dci[1]:+.3f}]")

per_db = pd.DataFrame({"db_id": db_of,
                       "with evidence": (need_c["full"].loc[qids] <= K).to_numpy(float),
                       "no evidence": (need_c["no evidence"].loc[qids] <= K).to_numpy(float)}
                      ).groupby("db_id").mean().round(3)
per_db["drop"] = (per_db["no evidence"] - per_db["with evidence"]).round(3)
print_df(per_db.sort_values("drop").reset_index(), "trained model, per database: how much does losing the hint hurt?")
explain("Evidence often names the exact column or quotes the stored value, so losing it hurts.\n"
        "The 'model − baseline' gap without evidence is the number that matters for a real product:\n"
        "it says how much the learned ranker helps when users just type a question.")

# ---------------------------------------------------------------------------
out = config.TABLE_DIR / f"ablation_results_{args.split}.csv"
res.drop(columns=["_d", "_lo", "_hi"]).to_csv(out, index=False)
scores.to_parquet(config.TABLE_DIR / f"ablation_scores_{args.split}.parquet", index=False)
console.print(f"\n[bold green]✅ saved results → {out.relative_to(config.ROOT)}[/bold green]")
