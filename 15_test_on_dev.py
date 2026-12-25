"""
STEP 15 — The honest test: train on BIRD train (69 databases), test ONCE on BIRD dev (11 databases).

Why this step exists. Everything in steps 06–14 was designed while looking at dev: which features
to build, which stop words, which bugs to fix. Cross-validation WITHIN dev (steps 09–14) keeps
databases apart, but the person designing the features (us) saw all of them. So the dev-CV numbers
are slightly optimistic. Here the model is trained only on train databases, and every choice is
made on train:

    number of trees        early stopping on 20% of TRAIN databases          (ranker.fit_final)
    k for the final schema smallest k with ≥ target coverage on TRAIN out-of-fold scores (09 --split train)
    features / settings    frozen (the 58 features of steps 06–08b, ranker.py settings)

Dev is then scored once. Nothing here is tuned on the dev numbers. If you change anything because
of this step's output, dev stops being a clean test set: say so when you report the numbers.

    15.1  the setup (what is trained on what)
    15.2  training the final model on all of train
    15.3  ranking quality on dev: random / BM25 / dev-CV model (earlier estimate) / train→dev model
    15.4  is it significantly better than BM25? (bootstrap by database, McNemar)
    15.5  the final schema on dev, with k chosen on train: coverage, size, per role, per database
    15.6  learning curve: does more training data help? (train on 5, 10, 20, 40, all train databases)
    15.7  what the final model relies on

Run (after steps 03–08b and 05, 09 with --split train; dev steps 03–09 already done):
      python 15_test_on_dev.py
      python 15_test_on_dev.py --skip-curve          (faster: no learning curve, which takes ~10–15 min)
      python 15_test_on_dev.py --no-evidence         (train_noev → dev_noev)
Out:  outputs/data/test_scores_<dev tag>.parquet, test_results_<dev tag>.csv,
      selected_schema_test_<dev tag>.parquet  (the schema per dev question → level 2)
      outputs/models/final_ranker_<train tag>.txt
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import config
from common import (console, evaluate_ranking, explain, header, load_schemas, load_training_table, ndcg_at_k,
                    parse_args, print_df, save_fig, seed_everything)
from ranker import RANKER_PARAMS, fit_final
from schema_select import fk_graph, primary_keys, select_schema


def _extra(p):
    p.add_argument("--target", type=float, default=0.90, help="coverage target used to choose k (on train)")
    p.add_argument("--skip-curve", action="store_true", help="skip the learning curve (15.6)")
    p.add_argument("--k", type=int, default=10, help="k for the ranking significance tests")


args = parse_args("Train on BIRD train, test once on BIRD dev", extra=_extra)
seed_everything()
SUF = "_noev" if args.no_evidence else ""
TR, TE = "train" + SUF, "dev" + SUF
K, B = args.k, 5000
KS = [2, 3, 5, 8, 10, 12, 15, 20, 25, 30]
keys = ["question_id", "table", "column"]

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
need = {"train labels (03 --split train)": config.TABLE_DIR / "labels_train.parquet",
        "train folds (05 --split train)": config.TABLE_DIR / "folds_train.parquet",
        f"train out-of-fold scores (09 --split train{' --no-evidence' if SUF else ''})":
            config.TABLE_DIR / f"oof_scores_{TR}.parquet",
        "dev labels (03)": config.TABLE_DIR / "labels_dev.parquet",
        "dev folds (05)": config.TABLE_DIR / "folds_dev.parquet"}
missing = [n for n, p in need.items() if not p.exists()]
if missing:
    console.print(f"[red]Missing: {missing}.[/red]\nRun on train first:  "
                  "for s in 03_extract_labels 04_build_candidates 05_make_splits 06_features_bm25 "
                  "07_features_values 08_features_table 08b_features_answer 09_train_ranker; "
                  f"do python $s.py --split train{' --no-evidence' if SUF else ''}; done")
    raise SystemExit(1)
train, groups = load_training_table("train", TR)
test, groups_te = load_training_table("dev", TE)
features = [f for g in groups.values() for f in g]
features_te = [f for g in groups_te.values() for f in g]
if features != features_te:
    console.print(f"[red]Train and dev have different features:\n  only train: "
                  f"{sorted(set(features) - set(features_te))}\n  only dev: {sorted(set(features_te) - set(features))}\n"
                  f"Re-run 06–08b on both splits.[/red]")
    raise SystemExit(1)
shared = set(train.db_id) & set(test.db_id)
assert not shared, f"databases in both train and dev: {shared}"

labels = {"train": pd.read_parquet(need["train labels (03 --split train)"]).set_index("question_id"),
          "dev": pd.read_parquet(need["dev labels (03)"]).set_index("question_id")}
schemas = {s: load_schemas(s, with_descriptions=False) for s in ("train", "dev")}
graphs = {s: {db: fk_graph(sc) for db, sc in schemas[s].items()} for s in schemas}
pks = {s: {db: primary_keys(sc) for db, sc in schemas[s].items()} for s in schemas}


def schema_coverage(frame: pd.DataFrame, score_col: str, split: str, ks: list[int]) -> pd.DataFrame:
    """Per question and k: final schema (top-k + FK fill + PKs) and whether it holds all gold columns."""
    lab = labels[split]
    f = frame[["question_id", "table", "column", score_col]].copy()
    f["key"] = list(zip(f.table.str.lower(), f.column.str.lower()))
    f = f.sort_values(["question_id", score_col, "table", "column"], ascending=[True, False, True, True])
    rows = []
    for qid, ranked in f.groupby("question_id", sort=False).key:
        ranked = list(ranked)
        q = lab.loc[qid]
        gold = {tuple(c.split(".", 1)) for c in q.gold_columns}
        roles = dict(r.lower().rsplit("=", 1) for r in q.gold_roles)
        for k in ks:
            sel = select_schema(ranked, graphs[split][q.db_id], pks[split][q.db_id], k, fill=True, add_pk=True)
            rows.append({"question_id": qid, "db_id": q.db_id, "k": k, "size": len(sel["columns"]),
                         "covered": gold <= sel["columns"], "columns": sel["columns"],
                         "roles_covered": [(r, tuple(tc.split(".", 1)) in sel["columns"]) for tc, r in roles.items()]})
    return pd.DataFrame(rows)


def smallest_k(cov: pd.DataFrame, target: float) -> int:
    by_k = cov.groupby("k").covered.mean()
    ok = by_k[by_k >= target]
    return int(ok.index.min()) if len(ok) else int(by_k.index.max())


# ---------------------------------------------------------------------------
header("15.1  The setup")
print_df(pd.DataFrame([
    {"": "train (fit the model, pick trees, pick k)", "databases": train.db_id.nunique(),
     "questions": train.question_id.nunique(), "candidate rows": len(train),
     "gold content cols": int((train.label_graded == 2).sum())},
    {"": "dev (scored ONCE, nothing tuned on it)", "databases": test.db_id.nunique(),
     "questions": test.question_id.nunique(), "candidate rows": len(test),
     "gold content cols": int((test.label_graded == 2).sum())},
]), f"{len(features)} features, LambdaRank settings from ranker.py (num_leaves {RANKER_PARAMS['num_leaves']}, "
    f"lr {RANKER_PARAMS['learning_rate']})")
explain("Train and dev share NO database, so dev questions come from databases the model has never\n"
        "seen: the same situation as a new user's database. This is the number to report.")

# ---------------------------------------------------------------------------
header("15.2  Training the final model on all of train")
t0 = time.time()
model, n_trees, curve = fit_final(train, features)
model.booster_.save_model(str(config.ROOT / "outputs" / "models" / f"final_ranker_{TR}.txt"))
console.print(f"trees (early stopping on 20% of train databases): [bold]{n_trees}[/bold]   "
              f"training time: {time.time() - t0:.0f}s")
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(curve, color="#1D9E75")
ax.axvline(n_trees, color="black", ls="--", lw=1, label=f"best = {n_trees} trees")
ax.set_xlabel("trees")
ax.set_ylabel("NDCG@10 on held-out TRAIN databases")
ax.set_title("Picking the number of trees (no dev data involved)")
ax.legend()
save_fig(fig, f"15_trees_{TR}")

scores = test[keys + ["db_id", "label_graded", "bm25_qe"]].copy()
scores["score_test"] = model.predict(test[features])
scores["score_random"] = 0.0
dev_oof_path = config.TABLE_DIR / f"oof_scores_{TE}.parquet"
if dev_oof_path.exists():
    scores = scores.merge(pd.read_parquet(dev_oof_path)[keys + ["score_lambdarank"]]
                          .rename(columns={"score_lambdarank": "score_devcv"}), on=keys, how="left")

# ---------------------------------------------------------------------------
header(f"15.3  Ranking quality on dev (k = {K})")
RANKERS = {"random": "score_random", "bm25_qe": "bm25_qe"}
if "score_devcv" in scores and scores.score_devcv.notna().all():
    RANKERS["model, CV within dev (earlier estimate)"] = "score_devcv"
RANKERS["model, trained on train (TEST)"] = "score_test"
need_c, need_a, rows = {}, {}, []
for nm, col in RANKERS.items():
    tab_c, need_c[nm] = evaluate_ranking(scores, col, [5, K, 20], gold="content", seed=config.SEED)
    tab_a, need_a[nm] = evaluate_ranking(scores, col, [K], gold="any", seed=config.SEED)
    rows.append({"ranker": nm, "NDCG@10": round(ndcg_at_k(scores, col, 10), 3),
                 "FullCov@5": tab_c.iloc[0]["FullCov@k"], f"FullCov@{K}": tab_c.iloc[1]["FullCov@k"],
                 "FullCov@20": tab_c.iloc[2]["FullCov@k"], f"FullCov@{K} all gold": tab_a.iloc[0]["FullCov@k"],
                 "k for 90% content": int(np.ceil(need_c[nm].quantile(0.9)))})
res = pd.DataFrame(rows)
print_df(res, "FullCov = share of dev questions with ALL their content gold columns in the top k")
if "model, CV within dev (earlier estimate)" in RANKERS:
    d = res.set_index("ranker")
    gap = d.loc["model, trained on train (TEST)", f"FullCov@{K}"] - d.loc["model, CV within dev (earlier estimate)", f"FullCov@{K}"]
    ratio = train.question_id.nunique() / (test.question_id.nunique() * 0.8)
    explain(f"TEST − dev-CV = {gap:+.3f}. Two things move this number in opposite directions:\n"
            f"  • the test model saw ~{ratio:.0f}× more training questions ({train.db_id.nunique()} databases vs ~9) → should help (+)\n"
            "  • features were designed looking at dev, so dev-CV may be optimistic → test may be lower (−)\n"
            "15.6 (learning curve) separates the two: it shows what more data alone is worth.")

# ---------------------------------------------------------------------------
header("15.4  Is the trained model significantly better than BM25 on dev?")
qids = need_c["bm25_qe"].index.to_numpy()
m = (need_c["model, trained on train (TEST)"].loc[qids] <= K).to_numpy()
b = (need_c["bm25_qe"].loc[qids] <= K).to_numpy()
db_of = scores.drop_duplicates("question_id").set_index("question_id").loc[qids, "db_id"].to_numpy()
diff = m.astype(float) - b.astype(float)
rng = np.random.default_rng(config.SEED)
q_boot = diff[rng.integers(0, len(diff), size=(B, len(diff)))].mean(axis=1)
dbs = np.unique(db_of)
s_ = pd.Series(diff).groupby(db_of).sum().reindex(dbs).to_numpy()
n_ = pd.Series(diff).groupby(db_of).size().reindex(dbs).to_numpy()
pick = rng.integers(0, len(dbs), size=(B, len(dbs)))
d_boot = s_[pick].sum(axis=1) / n_[pick].sum(axis=1)
only_m, only_b = int((m & ~b).sum()), int((~m & b).sum())
p = binomtest(only_m, only_m + only_b, 0.5).pvalue if only_m + only_b else 1.0
print_df(pd.DataFrame([{
    f"Δ FullCov@{K} (model − bm25)": f"{diff.mean():+.3f}",
    "95% CI (questions)": f"[{np.quantile(q_boot, .025):+.3f}, {np.quantile(q_boot, .975):+.3f}]",
    "95% CI (databases)": f"[{np.quantile(d_boot, .025):+.3f}, {np.quantile(d_boot, .975):+.3f}]",
    "only model covers": only_m, "only bm25 covers": only_b, "McNemar p": f"{p:.1e}"}]),
    "paired comparison on the same dev questions")
explain("The database interval is the honest one: 11 test databases is not many. If it stays above\n"
        "0, the model beats BM25 on databases it has never seen.")

# ---------------------------------------------------------------------------
header(f"15.5  The final schema on dev (top-k + FK fill + PKs), k chosen on TRAIN for {args.target:.0%}")
oof_tr = pd.read_parquet(need[f"train out-of-fold scores (09 --split train{' --no-evidence' if SUF else ''})"])
k_pick = {}
for nm, col in [("model", "score_lambdarank"), ("bm25", "bm25_qe")]:
    k_pick[nm] = smallest_k(schema_coverage(oof_tr, col, "train", KS), args.target)
console.print(f"k chosen on train out-of-fold scores: model [bold]{k_pick['model']}[/bold], "
              f"bm25 [bold]{k_pick['bm25']}[/bold]")
cov = {("model", k): c for k, c in schema_coverage(scores, "score_test", "dev", KS).groupby("k")}
cov.update({("bm25", k): c for k, c in schema_coverage(scores, "bm25_qe", "dev", KS).groupby("k")})
db_cols = {db: len(sc.columns) for db, sc in schemas["dev"].items()}


def summary(nm, k, label):
    c = cov[(nm, k)]
    per_db = c.groupby("db_id").covered.mean()
    return {"setting": label, "k": k, "all gold covered (micro)": round(c.covered.mean(), 3),
            "macro over databases": round(per_db.mean(), 3), "worst database": f"{per_db.min():.3f} ({per_db.idxmin()})",
            "avg columns shown": round(c["size"].mean(), 1),
            "% of database": f"{(c['size'] / c.db_id.map(db_cols)).mean():.0%}"}


final_rows = [summary("model", k_pick["model"], "model (TEST), k from train"),
              summary("bm25", k_pick["bm25"], "bm25, k from train"),
              summary("bm25", k_pick["model"], "bm25 at the model's k")]
print_df(pd.DataFrame(final_rows), "dev, final schema coverage at the operating points chosen on train")
explain(f"This is the headline for level 1: with k fixed in advance (from train), what share of\n"
        "NEW-database questions get a schema containing every column the SQL needs, and how big is it?")

curves = pd.DataFrame([{"ranker": nm, "k": k, "cov": c.covered.mean(), "size": c["size"].mean()}
                       for (nm, k), c in cov.items()])
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for nm, colr in [("model", "#1D9E75"), ("bm25", "#534AB7")]:
    g = curves[curves.ranker == nm].sort_values("k")
    ax.plot(g["size"], g["cov"], "-o", ms=3, color=colr, label=f"{nm} (dev)")
    kk = cov[(nm, k_pick[nm])]
    ax.scatter([kk["size"].mean()], [kk.covered.mean()], s=120, facecolors="none", edgecolors=colr, lw=2)
    ax.annotate(f"k={k_pick[nm]} (chosen on train)", (kk["size"].mean(), kk.covered.mean()),
                textcoords="offset points", xytext=(8, -14), fontsize=8, color=colr)
ax.axhline(args.target, color="grey", ls=":", lw=1)
ax.set_xlabel("average columns shown to the LLM")
ax.set_ylabel("dev questions with ALL gold columns in schema")
ax.set_title("Held-out test: final schema coverage vs size")
ax.legend(loc="lower right")
save_fig(fig, f"15_test_coverage_{TE}")

c_model = cov[("model", k_pick["model"])]
by_role = (pd.DataFrame([x for r in c_model.roles_covered for x in r], columns=["role", "covered"])
           .groupby("role").covered.agg(["size", "mean"]).rename(columns={"size": "gold columns", "mean": "covered"}))
print_df(by_role.round(3).sort_values("covered").reset_index(), f"model (TEST), k={k_pick['model']}: by column role")
per_db = pd.DataFrame({
    "questions": c_model.groupby("db_id").size(),
    "model covered": c_model.groupby("db_id").covered.mean().round(3),
    "bm25 covered": cov[("bm25", k_pick["bm25"])].groupby("db_id").covered.mean().round(3),
    "model cols": c_model.groupby("db_id")["size"].mean().round(1),
    "bm25 cols": cov[("bm25", k_pick["bm25"])].groupby("db_id")["size"].mean().round(1),
    "db columns": pd.Series(db_cols)}).sort_values("model covered")
print_df(per_db.rename_axis("db_id").reset_index(), "per dev database")

# ---------------------------------------------------------------------------
curve_rows = []
if not args.skip_curve:
    header("15.6  Learning curve: does more training data help?",
           "Train on random subsets of TRAIN databases (3 repeats each), test on dev every time.")
    train_dbs = np.array(sorted(train.db_id.unique()))
    sizes = sorted({n for n in (5, 10, 20, 40) if n < len(train_dbs)} | {len(train_dbs)})
    for n in sizes:
        for rep in range(1 if n == len(train_dbs) else 3):
            t0 = time.time()
            pick_dbs = np.random.default_rng(100 + rep).choice(train_dbs, n, replace=False)
            sub = train[train.db_id.isin(pick_dbs)]
            mdl, nt, _ = fit_final(sub, features, seed=config.SEED + rep)
            sc = scores[keys + ["label_graded"]].assign(s=mdl.predict(test[features]))
            _, nd = evaluate_ranking(sc, "s", [K], gold="content", seed=config.SEED)
            cv_ = schema_coverage(sc.assign(db_id=scores.db_id), "s", "dev", [k_pick["model"]])
            curve_rows.append({"train databases": n, "repeat": rep, "train questions": sub.question_id.nunique(),
                               "trees": nt, f"FullCov@{K} content": float((nd <= K).mean()),
                               "final coverage": float(cv_.covered.mean())})
            console.print(f"  {n:3d} databases ({sub.question_id.nunique():5d} questions), repeat {rep}: "
                          f"FullCov@{K} {curve_rows[-1][f'FullCov@{K} content']:.3f}, final coverage "
                          f"{curve_rows[-1]['final coverage']:.3f}, {nt} trees  ({time.time() - t0:.0f}s)")
    lc = pd.DataFrame(curve_rows)
    agg = lc.groupby("train databases").agg(**{
        "train questions": ("train questions", "mean"),
        f"FullCov@{K} content": (f"FullCov@{K} content", "mean"), "± (repeats)": (f"FullCov@{K} content", "std"),
        "final coverage": ("final coverage", "mean"), "± ": ("final coverage", "std")}).round(3).fillna(0)
    print_df(agg.reset_index(), "dev results vs amount of training data")
    fig, ax = plt.subplots(figsize=(8, 4))
    for col, colr in [(f"FullCov@{K} content", "#1D9E75"), ("final coverage", "#D85A30")]:
        g = lc.groupby("train databases")[col]
        ax.errorbar(g.mean().index, g.mean(), yerr=g.std().fillna(0), fmt="-o", capsize=3, color=colr, label=col)
    bm = res.set_index("ranker").loc["bm25_qe", f"FullCov@{K}"]
    ax.axhline(bm, color="#534AB7", ls=":", label=f"bm25 FullCov@{K}")
    ax.set_xscale("log")
    ax.set_xlabel("number of TRAIN databases used (log scale)")
    ax.set_ylabel("dev score")
    ax.set_title("Learning curve (test = dev every time)")
    ax.legend(fontsize=8)
    save_fig(fig, f"15_learning_curve_{TE}")
    explain("Still rising at the right edge → more (or more varied) training databases would help.\n"
            "Flat → the features, not the data, are the limit. The spread between repeats shows how\n"
            "much it matters WHICH databases you train on.")

# ---------------------------------------------------------------------------
header("15.7  What the final model relies on")
imp = pd.Series(model.booster_.feature_importance("gain"), index=features)
imp = (imp / imp.sum() * 100).round(1)
grp_of = {f: g for g, fs in groups.items() for f in fs}
print_df(imp.sort_values(ascending=False).head(15).rename("% of gain").reset_index()
         .rename(columns={"index": "feature"}).assign(group=lambda d: d.feature.map(grp_of)), "top 15 features")
print_df(imp.groupby(grp_of).sum().sort_values(ascending=False).rename("% of gain").reset_index()
         .rename(columns={"index": "group"}), "by group")

# ---------------------------------------------------------------------------
scores.drop(columns=["score_random"]).to_parquet(config.TABLE_DIR / f"test_scores_{TE}.parquet", index=False)
out_rows = res.assign(section="ranking").to_dict("records") + \
           [dict(r, section="final schema") for r in final_rows] + \
           [{"section": "learning curve", **r} for r in curve_rows]
pd.DataFrame(out_rows).to_csv(config.TABLE_DIR / f"test_results_{TE}.csv", index=False)
sel = c_model.assign(columns=c_model["columns"].map(lambda s: sorted(f"{t}.{c}" for t, c in s)))
sel[["question_id", "db_id", "k", "size", "covered", "columns"]].rename(
    columns={"size": "n_columns", "covered": "covers_all_gold"}).to_parquet(
    config.TABLE_DIR / f"selected_schema_test_{TE}.parquet", index=False)
console.print(f"\n[bold green]✅ saved test_scores_{TE}.parquet, test_results_{TE}.csv, "
              f"selected_schema_test_{TE}.parquet (→ level 2), models/final_ranker_{TR}.txt[/bold green]")
