"""
make_readme_figures.py — the charts in README.md, rebuilt from the saved run outputs.

Needs: outputs/data/test_scores_dev.parquet, labels_dev.parquet (steps 03, 15),
       prompts_dev.parquet (16), scored_azure-*_dev_{promptdev,test}.parquet (18) for both models,
       and for the loss curve outputs/sft_results/lora/train_log.csv (unzip sft_results.zip from Kaggle, step 28).
Writes: images/*.png

Run:  python make_readme_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from common import evaluate_ranking, load_schemas
from schema_select import fk_graph, primary_keys, select_schema

OUT = config.ROOT / "images"
OUT.mkdir(exist_ok=True)
D = config.TABLE_DIR

# light-surface palette (validated default slots 1–3) and text inks
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": INK})
MODELS = {"azure-gpt-4.1-mini": ("gpt-4.1-mini", BLUE),
          "azure-qwen-qwen3-coder-30b-a3b-instruct-fp8": ("Qwen3-Coder-30B-A3B", ORANGE)}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"saved images/{name}.png")


# ---------------------------------------------------------------------------
# 1. Level 1 ranking on held-out BIRD dev: share of questions whose top-k holds every content column
sc = pd.read_parquet(D / "test_scores_dev.parquet")
sc["random"] = np.random.default_rng(config.SEED).random(len(sc))
ks = list(range(1, 41))
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for col, name, color in [("score_test", "Our ranker (LightGBM, trained on BIRD train)", BLUE),
                         ("bm25_qe", "BM25 (question + hint)", AQUA), ("random", "Random", GREY)]:
    tab, _ = evaluate_ranking(sc, col, ks, gold="content", seed=config.SEED)
    ax.plot(tab.k, tab["FullCov@k"] * 100, color=color, lw=2)
    y = tab.set_index("k").loc[40, "FullCov@k"] * 100
    ax.annotate(name.split(" (")[0], (40, y), xytext=(6, 0), textcoords="offset points", va="center",
                color=INK, fontsize=9)
    if col == "score_test":
        v10 = tab.set_index("k").loc[10, "FullCov@k"] * 100
        ax.plot([10], [v10], "o", color=color, ms=8, mec="white", mew=2)
        ax.annotate(f"{v10:.1f}% at k = 10", (10, v10), xytext=(-105, 6), textcoords="offset points", fontsize=9)
ax.set_xlim(0, 48)
ax.set_ylim(0, 102)
ax.set_xlabel("k = columns kept (before the foreign-key fill)")
ax.set_ylabel("questions with every content column (%)")
ax.set_title("Level 1: ranking the columns of unseen databases (BIRD dev, 1,534 questions)")
save(fig, "level1_ranking")

# ---------------------------------------------------------------------------
# 2. Final schema (top-k + foreign-key fill + primary keys): coverage of ALL gold columns vs size
lab = pd.read_parquet(D / "labels_dev.parquet").set_index("question_id")
schemas = load_schemas("dev", with_descriptions=False)
graphs = {db: fk_graph(s) for db, s in schemas.items()}
pks = {db: primary_keys(s) for db, s in schemas.items()}
sc["key"] = list(zip(sc.table.str.lower(), sc.column.str.lower()))
kgrid = [5, 8, 10, 12, 15, 20, 25, 30, 40]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for col, name, color in [("score_test", "Our ranker", BLUE), ("bm25_qe", "BM25", AQUA)]:
    rows = []
    for qid, g in sc.sort_values(["question_id", col, "table", "column"],
                                 ascending=[True, False, True, True]).groupby("question_id", sort=False).key:
        q = lab.loc[qid]
        gold = {tuple(c.split(".", 1)) for c in q.gold_columns}
        ranked = list(g)
        for k in kgrid:
            sel = select_schema(ranked, graphs[q.db_id], pks[q.db_id], k)["columns"]
            rows.append((k, len(sel), gold <= sel))
    r = pd.DataFrame(rows, columns=["k", "size", "cov"]).groupby("k").mean()
    ax.plot(r["size"], r["cov"] * 100, "-o", color=color, lw=2, ms=6, mec="white", mew=1.5, label=name)
    if col == "score_test":
        p = r.loc[15]
        ax.plot([p["size"]], [p["cov"] * 100], "o", color=color, ms=10, mec="white", mew=2)
        ax.annotate(f"operating point k = 15\n{p['cov'] * 100:.1f}% of questions, {p['size']:.1f} columns",
                    (p["size"], p["cov"] * 100), xytext=(150, -105), textcoords="offset points", fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
full = np.mean([len(schemas[q.db_id].columns) for _, q in lab.iterrows()])
ax.axvline(full, color=GREY, ls=":", lw=1.5)
ax.annotate(f"full schema:\n{full:.0f} columns\non average", (full, 99), xytext=(-6, 0), textcoords="offset points",
            ha="right", va="top", fontsize=9, color=INK2)
ax.set_ylim(50, 101)
ax.set_xlabel("average columns in the schema sent to the LLM")
ax.set_ylabel("questions with every gold column (%)")
ax.set_title("Level 1: final schema size vs coverage (BIRD dev, k swept 5–40)")
ax.legend(loc="lower right")
save(fig, "level1_final_schema")

# ---------------------------------------------------------------------------
# 3. Level 2: accuracy vs prompt tokens, both models, all 11 dev databases
P = pd.read_parquet(D / "prompts_dev.parquet")[["question_id", "condition", "covers_all_gold"]]
frames = {}
for tag in MODELS:
    S = pd.concat([pd.read_parquet(D / f"scored_{tag}_dev_{s}.parquet") for s in ("promptdev", "test")])
    S = S[(S.repeat == 0) & S.scored].merge(P, on=["question_id", "condition"])
    S["correct"] = S.correct.astype(float)
    frames[tag] = S
LABEL = {"full": "full schema", "ours": "ours, k = 15", "ours_plus": "ours, k = 20", "bm25": "BM25", "oracle": "oracle"}
fig, ax = plt.subplots(figsize=(8, 4.8))
for tag, (name, color) in MODELS.items():
    g = frames[tag].groupby("condition").agg(ex=("correct", "mean"), tok=("prompt_tokens", "mean"))
    line = g.loc[["ours", "ours_plus", "full"]]
    ax.plot(line.tok, line.ex * 100, "-", color=color, lw=2, label=name, zorder=2)
    for c, r in g.iterrows():
        marker = {"bm25": "D", "oracle": "*"}.get(c, "o")
        ax.plot([r.tok], [r.ex * 100], marker, color=color if c != "bm25" else "white", mec=color, mew=2,
                ms=12 if c == "oracle" else 8, zorder=3)
        if tag.endswith("fp8"):
            off = {"ours": (6, -14), "ours_plus": (-10, 8), "full": (-30, 8), "bm25": (8, -3), "oracle": (10, -3)}[c]
            ax.annotate(LABEL[c], (r.tok, r.ex * 100), xytext=off, textcoords="offset points", fontsize=8.5)
ax.set_xscale("log")
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xticks([400, 700, 1000, 1500, 2000, 3500])
ax.set_xticklabels(["400", "700", "1,000", "1,500", "2,000", "3,500"])
ax.set_xlabel("average prompt tokens per question (log scale)")
ax.set_ylabel("execution accuracy (%)")
ax.set_title("Level 2: accuracy vs prompt size (BIRD dev, 1,534 questions, same prompts for both models)")
ax.legend(loc="lower right")
save(fig, "level2_accuracy_vs_tokens")

# ---------------------------------------------------------------------------
# 4. Where the loss comes from: questions our k = 15 schema covers vs misses
fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
for ax, (covered, title) in zip(axes, [(True, "schema covers every gold column"), (False, "schema misses a gold column")]):
    xs, labels = [], []
    for i, (tag, (name, color)) in enumerate(MODELS.items()):
        S = frames[tag]
        ours = S[S.condition == "ours"].set_index("question_id")
        qids = ours.index[ours.covers_all_gold == covered]
        full = S[S.condition == "full"].set_index("question_id").correct.reindex(qids).mean() * 100
        mine = ours.correct.reindex(qids).mean() * 100
        for j, (v, nm) in enumerate([(full, "full schema"), (mine, "ours, k = 15")]):
            x = i * 2.6 + j
            ax.bar(x, v, width=0.9, color=color if j == 0 else "white", edgecolor=color, linewidth=2,
                   hatch=None if j == 0 else "///")
            ax.annotate(f"{v:.1f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
        xs.append(i * 2.6 + 0.5)
        labels.append(name)
    n = len(qids)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_title(f"{title}\n({n:,} questions, {n / 1534:.0%})", fontsize=10)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("execution accuracy (%)")
axes[0].set_ylim(0, 80)
from matplotlib.patches import Patch
axes[1].legend(handles=[Patch(facecolor=GREY, edgecolor=GREY, label="full schema"),
                        Patch(facecolor="white", edgecolor=GREY, hatch="///", label="ours, k = 15")], loc="upper right")
fig.suptitle("Level 2: the accuracy cost comes only from the questions where a column is missing",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
save(fig, "level2_coverage_split")

# ---------------------------------------------------------------------------
# 5. Embedding features: coverage gain per k (train, out-of-fold). Values from 21_embed_compare.py, section 21.4
k = [8, 10, 12, 15, 20, 25, 30, 40]
base = [0.7966, 0.8468, 0.8791, 0.9114, 0.9421, 0.9568, 0.9658, 0.9767]
cand = [0.8133, 0.8588, 0.8881, 0.9177, 0.9468, 0.9612, 0.9695, 0.9819]
gain = [(c - b) * 100 for b, c in zip(base, cand)]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
xs = np.arange(len(k))
ax.bar(xs, gain, width=0.7, color=["#1b64be" if kk == 15 else "#9dc8f7" for kk in k])
for x, g in zip(xs, gain):
    ax.annotate(f"+{g:.2f}", (x, g), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
ax.axhline(1.0, color=INK2, ls="--", lw=1.2)
ax.annotate("bar to count as an improvement (+1.0 point, fixed in advance)", (len(k) - 0.6, 1.0), xytext=(0, 4),
            textcoords="offset points", ha="right", fontsize=8.5, color=INK2)
ax.set_xticks(xs)
ax.set_xticklabels([f"k = {kk}" + ("\n(tested)" if kk == 15 else "") for kk in k])
ax.set_ylim(0, 2.0)
ax.set_ylabel("coverage gain (points)")
ax.set_title("Embedding features (bge-small): gain over the 58-feature ranker, BIRD train out-of-fold")
ax.grid(axis="x", visible=False)
save(fig, "embedding_ablation")

# ---------------------------------------------------------------------------
# 6. Fine-tuning (steps 27-29): execution accuracy of four models under three schemas, BIRD dev (1,534 questions).
#    Values from 26_compare_models.py / scored_*_dev_{promptdev,test}.parquet (full dev = both sets).
EX = {  # model: (full, ours k=15, oracle)
    "Qwen2.5-Coder-1.5B\nbase": (26.1, 27.1, 34.7),
    "Qwen2.5-Coder-1.5B\n+ LoRA SFT (ours)": (43.8, 45.6, 53.7),
    "gpt-4.1-mini": (60.0, 57.8, 67.9),
    "Qwen3-Coder-30B-A3B": (62.8, 61.0, 71.2),
}
fig, ax = plt.subplots(figsize=(8.2, 4.2))
xs = np.arange(len(EX))
for j, (lab, color) in enumerate([("full schema (3,423 tokens)", GREY), ("ours, k = 15 (1,012 tokens)", BLUE),
                                  ("oracle schema (453 tokens)", AQUA)]):
    vals = [v[j] for v in EX.values()]
    ax.bar(xs + (j - 1) * 0.26, vals, width=0.24, color=color, label=lab)
    for x, v in zip(xs, vals):
        ax.annotate(f"{v:.1f}", (x + (j - 1) * 0.26, v), xytext=(0, 2), textcoords="offset points", ha="center",
                    fontsize=8, color=INK)
ax.annotate("LoRA fine-tuning:\n+17.7 (full) / +18.6 (ours)", (0.5, 62), ha="center", fontsize=9, color=ORANGE,
            fontweight="bold")
ax.set_xticks(xs)
ax.set_xticklabels(list(EX))
ax.set_ylabel("execution accuracy (%)")
ax.set_ylim(0, 80)
ax.legend(loc="upper left", fontsize=8.5, ncol=3)
ax.set_title("Fine-tuning a 1.5B model with LoRA: +18 points; for the small model, pruning helps (+1.8)")
ax.grid(axis="x", visible=False)
save(fig, "finetune_accuracy")

# 7. Fine-tuning loss (step 28 log; the curve is skipped if outputs/sft_results/ isn't there)
log_path = config.ROOT / "outputs" / "sft_results" / "lora" / "train_log.csv"
if log_path.exists():
    log = pd.read_csv(log_path)
    tr, va = log.dropna(subset=["train_loss"]), log.dropna(subset=["val_loss"])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(tr.step, tr.train_loss, color=BLUE, lw=1.5, alpha=0.85, label="train (BIRD train, 64 databases)")
    ax.plot(va.step, va.val_loss, color=ORANGE, lw=2, marker="o", ms=6, mec="white", mew=1.5,
            label="validation (5 held-out train databases)")
    for s, v in zip(va.step, va.val_loss):
        ax.annotate(f"{v:.3f}", (s, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_xlabel("optimizer step (32 examples each, 1 epoch)")
    ax.set_ylabel("cross-entropy per SQL token")
    ax.set_title("LoRA fine-tuning of Qwen2.5-Coder-1.5B on 2 × T4 (160 min)")
    ax.legend(fontsize=8.5)
    save(fig, "finetune_loss")
else:
    print(f"skipped finetune_loss: {log_path} not found (unzip sft_results.zip -d outputs/sft_results)")
