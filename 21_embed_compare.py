"""
STEP 21 — Do the embedding features (step 20) improve level 1? A test with the rule fixed in advance.

The decision rule is written down BEFORE any number is printed (21.0) and is not changed afterwards.

    PRIMARY   final-schema coverage at k (top-k + FK fill + PKs; k = 15 with evidence, 30 without),
              on BIRD train, out-of-fold (5 folds, whole databases held out), the same procedure
              as step 09. Baseline = the 58 features; candidate = 58 + the 12 embedding features.
    IMPROVED  if BOTH:  (a) the 95% bootstrap interval by DATABASE for the gain is above 0
                        (b) the gain is at least +1.0 point
              Why +1.0: level 2 showed a covered question scores ~45 points more EX than a missed one
              (60.3% vs 15.4%), so +1 point coverage ≈ +0.45 points EX, about the size of the LLM's
              run-to-run noise (sd 0.4). Anything smaller would not show up downstream.
    ALSO A WIN  same coverage with fewer columns: the smallest k reaching 90% train coverage drops
              by ≥ 2 (fewer prompt tokens at equal coverage).
    DEV       scored ONCE afterwards, as confirmation. Only 11 databases, so its interval is wide;
              we ask whether the gain keeps its sign, not for significance.

    21.0  the decision rule
    21.1  the two models (same data, same folds, same settings)
    21.2  training both with 5-fold grouped CV on train
    21.3  PRIMARY: final-schema coverage at k on train, paired, with the verdict
    21.4  secondary: ranking metrics, coverage vs schema size, k for 90%
    21.5  what the model uses (gain share of the new features)
    21.6  where it helps: per database, and questions it rescues
    21.7  dev, once: train on all of train, score dev

Run (after step 20 on both splits):
      python 20_embed_features.py --split train && python 20_embed_features.py && python 21_embed_compare.py
      python 21_embed_compare.py --no-evidence        (needs 20 with --no-evidence on both splits)
      python 21_embed_compare.py --skip-dev           (train-only, no dev look)
Out:  outputs/data/emb_compare_<tag>.csv, test_scores_dev_emb<_noev>.parquet (dev scores of both models)
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import config
from common import (console, explain, header, load_schemas, load_training_table, ndcg_at_k, evaluate_ranking,
                    parse_args, print_df, save_fig, seed_everything)
from ranker import cv_train, fit_final
from schema_select import fk_graph, primary_keys, select_schema


def _extra(p):
    p.add_argument("--k", type=int, default=None, help="k for the primary test (default 15, or 30 with --no-evidence)")
    p.add_argument("--target", type=float, default=0.90, help="coverage target for 'k for 90%%'")
    p.add_argument("--skip-dev", action="store_true", help="stop after the train analysis")


args = parse_args("Embedding features: pre-registered comparison", extra=_extra)
seed_everything()
SUF = "_noev" if args.no_evidence else ""
TR, TE = "train" + SUF, "dev" + SUF
K = args.k or (30 if args.no_evidence else 15)
MIN_GAIN, MIN_K_DROP, B = 0.010, 2, 5000
EX_PER_COV = 0.603 - 0.154                 # level 2: EX | covered − EX | missed (gpt-4.1-mini, test DBs)
KS = [8, 10, 12, 15, 20, 25, 30, 40]
keys = ["question_id", "table", "column"]
rng = np.random.default_rng(config.SEED)

# ---------------------------------------------------------------------------
header("21.0  The decision rule (fixed before looking at any result)")
print_df(pd.DataFrame([
    {"": "primary metric", "rule": f"final-schema coverage at k = {K}, BIRD train, out-of-fold by database"},
    {"": "improved if", "rule": f"95% CI by database > 0  AND  gain ≥ +{MIN_GAIN * 100:.1f} point"},
    {"": "also a win if", "rule": f"k needed for {args.target:.0%} coverage drops by ≥ {MIN_K_DROP}"},
    {"": "dev", "rule": "scored once afterwards; the gain should keep its sign"},
    {"": "rough EX effect", "rule": f"Δ EX ≈ {EX_PER_COV:.2f} × Δ coverage (from level 2)"}]),
    "written down first, not changed after", max_width=80)

# ---------------------------------------------------------------------------
header("21.1  The two models")
need = [config.TABLE_DIR / f"emb_feat_{TR}.parquet"] + ([] if args.skip_dev else
                                                        [config.TABLE_DIR / f"emb_feat_{TE}.parquet"])
missing = [p.name for p in need if not p.exists()]
if missing:
    console.print(f"[red]Missing {missing}. Run 20_embed_features.py --split train"
                  f"{' --no-evidence' if SUF else ''} (and without --split for dev) first.[/red]")
    raise SystemExit(1)


def with_emb(split: str, tag: str):
    df, groups = load_training_table(split, tag)
    emb = pd.read_parquet(config.TABLE_DIR / f"emb_feat_{tag}.parquet")
    df = df.merge(emb, on=keys, how="left")
    emb_cols = [c for c in emb.columns if c not in keys]
    assert df[emb_cols].notna().all().all(), f"emb_feat_{tag} does not cover every candidate row"
    return df.sort_values(keys).reset_index(drop=True), [f for g in groups.values() for f in g], emb_cols


train, base_feats, emb_feats = with_emb("train", TR)
cand_feats = base_feats + emb_feats
print_df(pd.DataFrame([
    {"model": "baseline (level 1 as reported)", "#features": len(base_feats), "features": "keys, BM25, values, table, answer type"},
    {"model": "candidate", "#features": len(cand_feats), "features": "the same + " + ", ".join(emb_feats[:4]) + ", …"}]),
    f"train: {train.question_id.nunique():,} questions, {train.db_id.nunique()} databases, {len(train):,} rows",
    max_width=70)
explain("Everything else is identical: same rows, same 5 database folds, same LightGBM settings,\n"
        "same early-stopping rule. Any difference comes from the 12 new columns.")

labels = pd.read_parquet(config.TABLE_DIR / "labels_train.parquet").set_index("question_id")
schemas = {"train": load_schemas("train", with_descriptions=False)}
graphs = {"train": {db: fk_graph(sc) for db, sc in schemas["train"].items()}}
pks = {"train": {db: primary_keys(sc) for db, sc in schemas["train"].items()}}
lab = {"train": labels}


def schema_coverage(frame, score_col, split, ks):
    """Per question and k: final schema (top-k + FK fill + PKs) and whether it holds all gold columns."""
    f = frame[keys + [score_col]].copy()
    f["key"] = list(zip(f.table.str.lower(), f.column.str.lower()))
    f = f.sort_values(["question_id", score_col, "table", "column"], ascending=[True, False, True, True])
    rows = []
    for qid, ranked in f.groupby("question_id", sort=False).key:
        ranked, q = list(ranked), lab[split].loc[qid]
        gold = {tuple(c.split(".", 1)) for c in q.gold_columns}
        for k in ks:
            sel = select_schema(ranked, graphs[split][q.db_id], pks[split][q.db_id], k, fill=True, add_pk=True)
            rows.append({"question_id": qid, "db_id": q.db_id, "k": k, "size": len(sel["columns"]),
                         "covered": gold <= sel["columns"], "missing": sorted(gold - sel["columns"])})
    return pd.DataFrame(rows)


def paired(a: np.ndarray, b: np.ndarray, db_of: np.ndarray) -> dict:
    """a, b: 0/1 per question (candidate, baseline). Gain with bootstrap CIs by question and by database."""
    diff = a.astype(float) - b.astype(float)
    q_boot = diff[rng.integers(0, len(diff), size=(B, len(diff)))].mean(axis=1)
    dbs = np.unique(db_of)
    s = pd.Series(diff).groupby(db_of).sum().reindex(dbs).to_numpy()
    n = pd.Series(diff).groupby(db_of).size().reindex(dbs).to_numpy()
    pick = rng.integers(0, len(dbs), size=(B, len(dbs)))
    d_boot = s[pick].sum(axis=1) / n[pick].sum(axis=1)
    up, down = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return {"gain": diff.mean(), "q_ci": np.quantile(q_boot, [.025, .975]), "db_ci": np.quantile(d_boot, [.025, .975]),
            "rescued": up, "lost": down, "p": binomtest(up, up + down, 0.5).pvalue if up + down else 1.0}


# ---------------------------------------------------------------------------
header("21.2  Training both models (5-fold CV, whole databases held out)")
scores = train[keys + ["db_id", "label_graded"]].copy()
imps = {}
for nm, feats in [("baseline", base_feats), ("candidate", cand_feats)]:
    t0 = time.time()
    scores[nm], info, imp, _ = cv_train(train, feats, "lambdarank")
    imps[nm] = pd.concat(imp, axis=1).mean(axis=1)
    console.print(f"  ✓ {nm:9s} {len(feats)} features   trees per fold {[i['trees'] for i in info]}   "
                  f"{time.time() - t0:.0f}s")
old = config.TABLE_DIR / f"oof_scores_{TR}.parquet"
if old.exists():
    chk = scores.merge(pd.read_parquet(old)[keys + ["score_lambdarank"]], on=keys, how="inner")
    dmax = float((chk.baseline - chk.score_lambdarank).abs().max())
    console.print(f"sanity check: baseline vs step 09's saved scores, max |difference| = {dmax:.2e} "
                  f"({'identical: the baseline is level 1 as reported' if dmax < 1e-6 else 'NOT identical: check settings or versions'})")

# ---------------------------------------------------------------------------
header(f"21.3  PRIMARY: final-schema coverage at k = {K} on train (out-of-fold)")
cov = {nm: schema_coverage(scores, nm, "train", KS) for nm in ("baseline", "candidate")}
at_k = {nm: c[c.k == K].set_index("question_id").sort_index() for nm, c in cov.items()}
qids = at_k["baseline"].index.to_numpy()
db_of = at_k["baseline"].db_id.to_numpy()
pr = paired(at_k["candidate"].covered.to_numpy(), at_k["baseline"].covered.to_numpy(), db_of)
print_df(pd.DataFrame([
    {"model": "baseline", f"coverage @ k={K}": f"{at_k['baseline'].covered.mean():.3f}",
     "avg columns shown": round(at_k["baseline"]["size"].mean(), 1)},
    {"model": "candidate", f"coverage @ k={K}": f"{at_k['candidate'].covered.mean():.3f}",
     "avg columns shown": round(at_k["candidate"]["size"].mean(), 1)}]), f"{len(qids):,} train questions")
print_df(pd.DataFrame([{
    "gain (points)": f"{pr['gain'] * 100:+.2f}",
    "95% CI, by question": f"[{pr['q_ci'][0] * 100:+.2f}, {pr['q_ci'][1] * 100:+.2f}]",
    "95% CI, by database": f"[{pr['db_ci'][0] * 100:+.2f}, {pr['db_ci'][1] * 100:+.2f}]",
    "rescued / lost questions": f"{pr['rescued']} / {pr['lost']}", "McNemar p": f"{pr['p']:.1e}"}]),
    "candidate − baseline, same questions")

k90 = {nm: next((k for k in KS if c[c.k == k].covered.mean() >= args.target), max(KS)) for nm, c in cov.items()}
stat_ok, size_ok = pr["db_ci"][0] > 0, pr["gain"] >= MIN_GAIN
k_win = k90["baseline"] - k90["candidate"] >= MIN_K_DROP
verdict = ("IMPROVED" if stat_ok and size_ok else "WIN ON SIZE (same coverage, fewer columns)" if k_win
           else "REAL BUT TOO SMALL TO MATTER" if stat_ok else "NO IMPROVEMENT")
print_df(pd.DataFrame([
    {"check": "(a) CI by database above 0", "result": f"{'yes' if stat_ok else 'no'}  (lower end {pr['db_ci'][0] * 100:+.2f})"},
    {"check": f"(b) gain ≥ +{MIN_GAIN * 100:.1f} point", "result": f"{'yes' if size_ok else 'no'}  ({pr['gain'] * 100:+.2f})"},
    {"check": f"k for {args.target:.0%} drops by ≥ {MIN_K_DROP}",
     "result": f"{'yes' if k_win else 'no'}  (baseline {k90['baseline']}, candidate {k90['candidate']})"},
    {"check": "rough EX effect at this gain", "result": f"{pr['gain'] * EX_PER_COV * 100:+.2f} points"},
    {"check": "VERDICT", "result": verdict}]), "the rule from 21.0", max_width=70)
explain("The database interval is the one that counts: questions from the same database are\n"
        "correlated, so resampling databases is the honest way to ask 'would this hold on new ones?'.\n"
        "The EX line is an upper-ish estimate: rescued questions tend to be harder than average.")

# ---------------------------------------------------------------------------
header("21.4  Secondary: ranking quality and coverage vs schema size")
rows = []
for nm in ("baseline", "candidate"):
    _, need_c = evaluate_ranking(scores, nm, [10], gold="content", seed=config.SEED)
    _, need_a = evaluate_ranking(scores, nm, [10], gold="any", seed=config.SEED)
    rows.append({"model": nm, "NDCG@10": round(ndcg_at_k(scores, nm, 10), 4),
                 "FullCov@10 content": round(float((need_c <= 10).mean()), 4),
                 "FullCov@10 all gold": round(float((need_a <= 10).mean()), 4),
                 f"k for {args.target:.0%} final coverage": k90[nm],
                 "avg columns at that k": round(cov[nm][cov[nm].k == k90[nm]]["size"].mean(), 1)})
print_df(pd.DataFrame(rows), "train, out-of-fold")
curve = pd.concat([c.groupby("k").agg(cov=("covered", "mean"), size=("size", "mean")).assign(model=nm)
                   for nm, c in cov.items()]).reset_index()
print_df(curve.pivot(index="k", columns="model", values="cov").round(4).reset_index(), "final coverage by k")
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for nm, colr in [("baseline", "#888780"), ("candidate", "#534AB7")]:
    g = curve[curve.model == nm]
    ax.plot(g["size"], g["cov"], "-o", ms=4, color=colr, label=nm)
    for _, r in g.iterrows():
        if nm == "candidate":
            ax.annotate(f"k={int(r.k)}", (r["size"], r["cov"]), textcoords="offset points", xytext=(4, -11),
                        fontsize=7, color=colr)
ax.axhline(args.target, color="grey", ls=":", lw=1)
ax.set_xlabel("average columns in the final schema")
ax.set_ylabel("share of questions with every gold column")
ax.set_title(f"Coverage vs schema size, train out-of-fold ({TR})")
ax.legend()
save_fig(fig, f"21_coverage_vs_size_{TR}")
explain("A curve that sits higher at the same x is better: more questions covered for the same\n"
        "number of columns (= prompt tokens).")

# ---------------------------------------------------------------------------
header("21.5  What the candidate model uses")
imp = imps["candidate"] / imps["candidate"].sum()
print_df(pd.DataFrame([{"group": "12 embedding features", "share of total gain": f"{imp[emb_feats].sum():.1%}"},
                       {"group": f"{len(base_feats)} level-1 features", "share of total gain": f"{imp[base_feats].sum():.1%}"}]),
         "gain importance, averaged over the 5 folds")
top = imp.sort_values(ascending=False).head(15).rename("share").reset_index().rename(columns={"index": "feature"})
top["new?"] = top.feature.isin(emb_feats).map({True: "★ embedding", False: ""})
top["share"] = top["share"].map(lambda v: f"{v:.1%}")
print_df(top, "top 15 features", highlight_col="new?")
explain("Correlated features share credit, so this shows USE, not value. 21.3 is the value test.")

# ---------------------------------------------------------------------------
header("21.6  Where it helps")
per_db = pd.DataFrame({"baseline": at_k["baseline"].groupby("db_id").covered.mean(),
                       "candidate": at_k["candidate"].groupby("db_id").covered.mean(),
                       "questions": at_k["baseline"].groupby("db_id").size()})
per_db["Δ"] = per_db.candidate - per_db.baseline
per_db = per_db.sort_values("Δ")
show = pd.concat([per_db.tail(6)[::-1], per_db.head(4)]).round(3).reset_index()
print_df(show, f"coverage at k = {K} by database: most improved, then most hurt")
console.print(f"databases improved / unchanged / hurt: {(per_db['Δ'] > 0).sum()} / "
              f"{(per_db['Δ'] == 0).sum()} / {(per_db['Δ'] < 0).sum()}")
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(range(len(per_db)), per_db["Δ"] * 100, color=np.where(per_db["Δ"] >= 0, "#534AB7", "#D85A30"))
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks([])
ax.set_xlabel(f"{len(per_db)} train databases, sorted by change")
ax.set_ylabel(f"Δ coverage at k={K} (points)")
ax.set_title("Per-database change, candidate − baseline (train, out-of-fold)")
save_fig(fig, f"21_per_db_{TR}")

rescued = at_k["candidate"].covered & ~at_k["baseline"].covered
rows = []
for qid in at_k["candidate"][rescued].sample(min(8, int(rescued.sum())), random_state=config.SEED).index:
    q = labels.loc[qid]
    rows.append({"question": q.question[:60], "database": q.db_id,
                 "column the baseline left out": ", ".join(".".join(m) for m in at_k["baseline"].loc[qid, "missing"])[:40]})
if rows:
    print_df(pd.DataFrame(rows), "questions the candidate rescues (random sample)", max_width=60)

# ---------------------------------------------------------------------------
results = [{"section": "train", "model": nm, "k": K, "coverage": at_k[nm].covered.mean(),
            "avg columns": at_k[nm]["size"].mean(), "k for target": k90[nm]} for nm in ("baseline", "candidate")]
results.append({"section": "train", "model": "candidate − baseline", "k": K, "coverage": pr["gain"],
                "ci_db_low": pr["db_ci"][0], "ci_db_high": pr["db_ci"][1], "verdict": verdict})

if not args.skip_dev:
    header("21.7  Dev, once: train on all of train, score dev")
    dev, base_te, emb_te = with_emb("dev", TE)
    assert base_te == base_feats and emb_te == emb_feats, "train and dev have different features"
    lab["dev"] = pd.read_parquet(config.TABLE_DIR / "labels_dev.parquet").set_index("question_id")
    schemas["dev"] = load_schemas("dev", with_descriptions=False)
    graphs["dev"] = {db: fk_graph(sc) for db, sc in schemas["dev"].items()}
    pks["dev"] = {db: primary_keys(sc) for db, sc in schemas["dev"].items()}
    dsc = dev[keys + ["db_id", "label_graded"]].copy()
    for nm, feats in [("baseline", base_feats), ("candidate", cand_feats)]:
        t0 = time.time()
        model, trees, _ = fit_final(train, feats)
        dsc[nm] = model.predict(dev[feats])
        console.print(f"  ✓ {nm:9s} {trees} trees, {time.time() - t0:.0f}s")
    dcov = {nm: schema_coverage(dsc, nm, "dev", sorted({K, k90[nm]})) for nm in ("baseline", "candidate")}
    rows = []
    for label_, kb, kc in [(f"same k = {K}", K, K), ("each at its own k for 90% (from train)", k90["baseline"], k90["candidate"])]:
        b = dcov["baseline"][dcov["baseline"].k == kb].set_index("question_id").sort_index()
        c = dcov["candidate"][dcov["candidate"].k == kc].set_index("question_id").sort_index()
        p = paired(c.covered.to_numpy(), b.covered.to_numpy(), b.db_id.to_numpy())
        rows.append({"comparison": label_, "baseline": f"{b.covered.mean():.3f} ({b['size'].mean():.1f} cols)",
                     "candidate": f"{c.covered.mean():.3f} ({c['size'].mean():.1f} cols)",
                     "gain (points)": f"{p['gain'] * 100:+.2f}",
                     "95% CI by database": f"[{p['db_ci'][0] * 100:+.1f}, {p['db_ci'][1] * 100:+.1f}]",
                     "rescued / lost": f"{p['rescued']} / {p['lost']}",
                     "rough Δ EX": f"{p['gain'] * EX_PER_COV * 100:+.2f}"})
        results.append({"section": "dev", "model": "candidate − baseline", "k": kc, "coverage": p["gain"],
                         "ci_db_low": p["db_ci"][0], "ci_db_high": p["db_ci"][1]})
    print_df(pd.DataFrame(rows), f"dev, {dsc.question_id.nunique():,} questions, {dsc.db_id.nunique()} databases",
             max_width=45)
    same_sign = (rows[0]["gain (points)"].startswith("+") == (pr["gain"] > 0))
    explain(f"Train verdict: {verdict}. Dev gain {'keeps' if same_sign else 'does NOT keep'} the train sign.\n"
            "Dev has 11 databases, so its interval is wide: read the sign, not the significance.\n"
            "Dev is now used: report it as such, and don't tune anything on it.")
    out_scores = config.TABLE_DIR / f"test_scores_dev_emb{SUF}.parquet"
    dsc.to_parquet(out_scores, index=False)
    console.print(f"[green]saved dev scores of both models → {out_scores.relative_to(config.ROOT)}[/green]")

out = config.TABLE_DIR / f"emb_compare_{TR}.csv"
pd.DataFrame(results).to_csv(out, index=False)
console.print(f"\n[bold green]✅ verdict: {verdict}   results → {out.relative_to(config.ROOT)}[/bold green]")
