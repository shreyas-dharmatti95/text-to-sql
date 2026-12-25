"""
STEP 9 — Train the schema ranker (LightGBM LambdaRank) with honest cross-validation.

    for each of the 5 folds (whole databases held out):
        training folds ──split by database──► inner-train  +  inner-validation
        fit LambdaRank on inner-train, stop adding trees when NDCG@10 on inner-validation stops improving
        refit on ALL training folds with that number of trees
        score every column of the held-out fold's questions   ← out-of-fold (OOF) predictions

Every question ends up with scores from a model that never saw its database. We train two
models the same way so we can tell whether the RANKING objective matters, or just the features:

    lambdarank : LGBMRanker, objective = lambdarank, labels 0/1/2 with gains 0/1/3
    pointwise  : LGBMClassifier, "is this column used at all?" (label > 0), same features

Outputs
    outputs/data/oof_scores_<split>.parquet     question_id, table, column, fold, labels, both scores
    outputs/data/feature_importance_<split>.parquet
    outputs/models/<tag>_fold<k>_lambdarank.txt   (LightGBM model files)

    <tag> is the split ("dev"), or "dev_noev" with --no-evidence (needs 06–08 run with --no-evidence).

Run:  python 09_train_ranker.py              (needs steps 03–08)
      python 09_train_ranker.py --no-evidence
      python 09_train_ranker.py --qid 895
macOS: if importing lightgbm fails with a libomp error →  brew install libomp
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.panel import Panel

import config
from common import (console, evaluate_ranking, explain, header, load_training_table, ndcg_at_k,
                    parse_args, print_df, save_fig, seed_everything)
from ranker import RANKER_PARAMS, cv_train

args = parse_args("Train the LambdaRank schema ranker",
                  extra=lambda p: p.add_argument("--qid", type=int, default=89,
                                                 help="question to walk through"))
seed_everything()
MODEL_DIR = config.OUT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
# Model settings, early stopping and the CV loop live in ranker.py (shared with 11_ablations.py).

# ---------------------------------------------------------------------------
header("9.1  The training table")
df, groups = load_training_table(args.split, args.tag)
features = [f for g in groups.values() for f in g]
console.print(f"rows: {len(df):,}   questions: {df.question_id.nunique():,}   "
              f"databases: {df.db_id.nunique()}   folds: {df.fold.nunique()}")
print_df(pd.DataFrame([{"group": g, "#": len(v), "features": ", ".join(v)} for g, v in groups.items()]),
         f"X = {len(features)} features", max_width=110)
print_df(pd.DataFrame([{"setting": k, "value": str(v)} for k, v in RANKER_PARAMS.items()]),
         "LambdaRank settings", max_width=40)
explain("y = label_graded (2 content, 1 join-only, 0 unused). group = rows per question.\n"
        "Identifiers and labels are never features; the feature list comes only from steps 04–08.")


# ---------------------------------------------------------------------------
header("9.2  Cross-validation: 5 rounds, each holding out whole databases")
t_all = time.time()
df["score_lambdarank"], info, importances, curves = cv_train(
    df, features, "lambdarank", save_models_as=str(MODEL_DIR / f"{args.tag}_fold{{fold}}_lambdarank.txt"))
df["score_pointwise"], _, _, _ = cv_train(df, features, "pointwise")
fold_rows = []
for r in info:
    held = df.loc[r.pop("_test_index")]
    r["NDCG@10 bm25"] = round(ndcg_at_k(held, "bm25_qe", 10), 3)
    r["NDCG@10 model"] = round(ndcg_at_k(held, "score_lambdarank", 10), 3)
    fold_rows.append(r)
print_df(pd.DataFrame(fold_rows), "one row per cross-validation round (NDCG on the HELD-OUT databases)",
         max_width=48)
console.print(f"total training time (both models): {time.time() - t_all:.0f}s")

fig, ax = plt.subplots(figsize=(8, 4.2))
for fold, curve in curves.items():
    ax.plot(range(1, len(curve) + 1), curve, lw=1.2, label=f"fold {fold}")
ax.set_xlabel("number of trees")
ax.set_ylabel("NDCG@10 on inner-validation databases")
ax.set_title("Learning curves: early stopping picks where each curve stops improving")
ax.legend(fontsize=8)
save_fig(fig, f"09_learning_curves_{args.tag}")
explain("Each curve rises as trees are added, then flattens or dips once the model starts\n"
        "memorising its training databases. Early stopping keeps the number of trees at the peak.\n"
        "Held-out NDCG in the table is the honest number: those databases were never touched.")

# ---------------------------------------------------------------------------
header("9.3  First look: out-of-fold results for all 1,534 questions",
       "Full statistics (confidence intervals, significance, per-database) come in step 10.")
df["score_random"] = 0.0
ks = [3, 5, 10, 15, 20]
rows = []
for nm, col in [("random", "score_random"), ("bm25_qe (best single feature)", "bm25_qe"),
                ("pointwise classifier", "score_pointwise"), ("LambdaRank", "score_lambdarank")]:
    con, need_c = evaluate_ranking(df, col, ks, gold="content", seed=config.SEED)
    allg, need_a = evaluate_ranking(df, col, ks, gold="any", seed=config.SEED)
    c, a = con.set_index("k"), allg.set_index("k")
    rows.append({"ranker": nm, "NDCG@10": round(ndcg_at_k(df, col, 10), 3),
                 "FullCov@5": c.loc[5, "FullCov@k"], "FullCov@10": c.loc[10, "FullCov@k"],
                 "FullCov@20": c.loc[20, "FullCov@k"], "median k (content)": int(need_c.median()),
                 "FullCov@20 all gold": a.loc[20, "FullCov@k"], "median k (all)": int(need_a.median())})
print_df(pd.DataFrame(rows), "FullCov = share of questions with ALL their (content) gold columns in the top k")
explain("If LambdaRank beats bm25_qe, the 44 features combined are worth more than the best one\n"
        "alone. If it also beats the pointwise classifier, the ranking objective itself helps.")

# ---------------------------------------------------------------------------
qid = args.qid if args.qid in set(df.question_id) else int(df.question_id.iloc[0])
header(f"9.4  Question {qid}: BM25 ranking vs model ranking")
q = pd.read_parquet(config.TABLE_DIR / f"labels_{args.split}.parquet").set_index("question_id").loc[qid]
console.print(Panel(f"[bold yellow]Q:[/bold yellow] {q.question}\n[bold cyan]evidence:[/bold cyan] "
                    f"{q.evidence or '(none)'}", expand=False))
g = df[df.question_id == qid].copy()
g["name"] = g.table + "." + g.column
g["gold"] = g.label_graded.map({2: "★ content", 1: "☆ join", 0: ""})
g["bm25 rank"] = g.bm25_qe.rank(ascending=False, method="first").astype(int)
g["model rank"] = g.score_lambdarank.rank(ascending=False, method="first").astype(int)
top = g.sort_values("model rank").head(10)
golds_below = g[(g.label_graded > 0) & (g["model rank"] > 10)].sort_values("model rank")
print_df(pd.concat([top, golds_below])[["model rank", "bm25 rank", "name", "gold", "score_lambdarank"]]
         .round(3), "model's top 10 (then any gold columns ranked lower)", highlight_col="gold")
for nm, col in [("bm25", "bm25 rank"), ("model", "model rank")]:
    r = g.loc[g.label_graded > 0, col]
    rc = g.loc[g.label_graded == 2, col]
    console.print(f"{nm:6s}: columns needed to cover all content = [bold]{rc.max()}[/bold],  "
                  f"all gold = [bold]{r.max()}[/bold]")
explain("Compare the two rank columns: the model should lift the join keys and push down\n"
        "decoys like trans.balance, which ranks high on words alone.")

# ---------------------------------------------------------------------------
header("9.5  What the model relies on (feature importance, total gain, averaged over folds)")
imp = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False)
imp_share = (imp / imp.sum() * 100).round(1)
group_of = {f: g for g, fs in groups.items() for f in fs}
imp_df = pd.DataFrame({"feature": imp.index, "group": [group_of[f] for f in imp.index],
                       "% of total gain": imp_share.values})
print_df(imp_df.head(20), "top 20 features")
print_df(imp_df.groupby("group")["% of total gain"].sum().sort_values(ascending=False).reset_index(),
         "by feature group")
fig, ax = plt.subplots(figsize=(8, 7))
top20 = imp_df.head(20)[::-1]
colors = {"keys": "#888780", "feat_bm25": "#534AB7", "feat_values": "#D85A30", "feat_table": "#1D9E75"}
ax.barh(top20.feature, top20["% of total gain"], color=[colors[g] for g in top20.group])
ax.set_xlabel("% of total split gain")
ax.set_title("Top 20 features (purple BM25, coral values, teal table, gray keys)")
save_fig(fig, f"09_feature_importance_{args.tag}")
explain("Gain = how much each feature's splits reduced the loss. It shows what the trees USE,\n"
        "not causal importance: correlated features share credit. Ablations (later) answer\n"
        "'what happens if this group is removed?' more reliably.")

# ---------------------------------------------------------------------------
oof_path = config.TABLE_DIR / f"oof_scores_{args.tag}.parquet"
df[["question_id", "db_id", "table", "column", "fold", "label", "label_graded", "table_label",
    "is_pk", "is_fk", "bm25_qe", "score_lambdarank", "score_pointwise"]].to_parquet(oof_path, index=False)
imp_df.to_parquet(config.TABLE_DIR / f"feature_importance_{args.tag}.parquet", index=False)
console.print(f"\n[bold green]✅ saved out-of-fold scores → {oof_path.relative_to(config.ROOT)}[/bold green]")
console.print(f"[bold green]✅ saved {df.fold.nunique()} models → {MODEL_DIR.relative_to(config.ROOT)}/[/bold green]")
