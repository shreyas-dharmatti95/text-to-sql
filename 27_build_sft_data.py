"""
STEP 27 — Fine-tuning data: turn BIRD train into (prompt → gold SQL) pairs for a small open model.

So far the LLM was frozen. Here a small model (Qwen2.5-Coder-1.5B-Instruct) is fine-tuned with LoRA on
BIRD train, then scored on dev exactly like gpt-4.1-mini and Qwen3-Coder (steps 18, 19, 26).

Each train question becomes ONE example, written in exactly the step-16 prompt format:

    pruned (70%)   top-15 columns by the level-1 ranker + FK fill + PKs
    full   (30%)   every column of the database

The pruned schemas use the ranker's OUT-OF-FOLD train scores (step 09), not the gold columns. The
ranker never saw a question's database when it scored it, so ~9% of pruned training prompts miss a
needed column, as at test time. The model sees realistic schemas, not perfect ones.

A few train databases are held out as a validation set (eval loss during training), split by DATABASE
like everything else in this project. Dev is untouched: it is only used for the final scoring.

    27.0  check: the shared prompt builder reproduces step 16's dev prompts exactly
    27.1  check: every gold query uses only columns the schema has (BIRD train has some that don't)
    27.2  the examples: pruned vs full, schema size, coverage of the gold columns
    27.3  prompt lengths, and examples too long for training (full → pruned swap)
    27.4  train / validation split by database
    27.5  one training example, as the model will see it
    27.6  what goes to Kaggle

Run:  python 27_build_sft_data.py                    (needs train OOF scores, values_train.pkl, prompts_dev)
      python 27_build_sft_data.py --full-share 0.3 --max-len 6144
Out:  outputs/sft/sft_train.jsonl, sft_val.jsonl, dev_prompts.jsonl, 28_sft_train.py, 29_sft_generate.py,
      sft_kaggle.ipynb   (upload this folder to Kaggle as one dataset)
"""
import json
import random
import shutil
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.panel import Panel

import config
from common import console, explain, header, load_schemas, parse_args, print_df, save_fig, seed_everything
from llm_client import est_tokens
from prompt_builder import build_messages, render_schema
from schema_select import fk_graph, primary_keys, select_schema
from value_index import load_values

QWEN_PER_GPT_TOKEN = 1.10      # Qwen's tokenizer gives ~9% more tokens than gpt's on these prompts (3,423 vs 3,131)
SFT_DIR = config.OUT_DIR / "sft"
KAGGLE_FILES = ["28_sft_train.py", "29_sft_generate.py", "kaggle/sft_kaggle.ipynb"]


def _extra(p):
    p.add_argument("--full-share", type=float, default=0.30, help="share of examples with the full schema")
    p.add_argument("--max-len", type=int, default=6144, help="max Qwen tokens per example (prompt + SQL)")
    p.add_argument("--val-questions", type=int, default=400, help="hold out whole databases until this many")
    p.add_argument("--k", type=int, default=None, help="k for pruned prompts (default: the k chosen on train)")


args = parse_args("Build the fine-tuning data", extra=_extra)
args.split = "train"
seed_everything()
SUF = "_noev" if args.no_evidence else ""
HINTS = not args.no_evidence
SFT_DIR.mkdir(parents=True, exist_ok=True)

need = {"train out-of-fold scores (09 --split train)": config.TABLE_DIR / f"oof_scores_train{SUF}.parquet",
        "train labels (03 --split train)": config.TABLE_DIR / "labels_train.parquet",
        "dev prompts (16)": config.TABLE_DIR / f"prompts_dev{SUF}.parquet",
        "k chosen on train (15)": config.TABLE_DIR / f"test_results_dev{SUF}.csv"}
missing = [f"{k}: {p.name}" for k, p in need.items() if not p.exists()]
if missing:
    console.print("[red]Missing inputs:\n  " + "\n  ".join(missing) + "[/red]")
    raise SystemExit(1)

res15 = pd.read_csv(need["k chosen on train (15)"])
K = args.k or int(res15[res15.section == "final schema"].set_index("setting").loc["model (TEST), k from train", "k"])
labels = pd.read_parquet(need["train labels (03 --split train)"]).set_index("question_id")
oof = pd.read_parquet(need["train out-of-fold scores (09 --split train)"])
dev_prompts = pd.read_parquet(need["dev prompts (16)"])
VERSION = dev_prompts.prompt_version.iloc[0]

# ---------------------------------------------------------------------------
header("27.0  Check: the shared prompt builder writes exactly step 16's prompts",
       "prompt_builder.py is used for train here; step 16 wrote dev. Rebuild 30 dev prompts and compare.")
dev_schemas = load_schemas("dev")
dev_values = load_values("dev", dev_schemas, log=lambda m: console.print(f"[dim]{m}[/dim]"))
dev_labels = pd.read_parquet(config.TABLE_DIR / "labels_dev.parquet").set_index("question_id")
dev_scores = pd.read_parquet(config.TABLE_DIR / f"test_scores_dev{SUF}.parquet")
dev_scores["key"] = list(zip(dev_scores.table.str.lower(), dev_scores.column.str.lower()))
check = dev_prompts[dev_prompts.condition.isin(["ours", "full"])].sample(30, random_state=config.SEED)
same = 0
for r in check.itertuples():
    s = dev_schemas[r.db_id]
    keep = None
    if r.condition == "ours":
        ranked = list(dev_scores[dev_scores.question_id == r.question_id]
                      .sort_values(["score_test", "table", "column"], ascending=[False, True, True]).key)
        keep = select_schema(ranked, fk_graph(s), primary_keys(s), int(r.k))["columns"]
    lab = dev_labels.loc[r.question_id]
    msgs = build_messages(render_schema(s, keep, dev_values), lab.question, lab.evidence, HINTS, VERSION)
    same += (msgs[0]["content"] == r.system) and (msgs[1]["content"] == r.user)
console.print(f"identical prompts: [bold]{same} / {len(check)}[/bold]")
if same < len(check):
    console.print("[red]The rebuilt prompts differ from step 16's. Re-run 16_build_prompts.py, then this step.[/red]")
    raise SystemExit(1)
explain("Train prompts are written by the same code as the dev prompts the model will be scored on,\n"
        "so fine-tuning teaches exactly the input format it meets at test time.")

# ---------------------------------------------------------------------------
schemas = load_schemas("train")
values = load_values("train", schemas, log=lambda m: console.print(f"[dim]{m}[/dim]"))
graphs = {db: fk_graph(s) for db, s in schemas.items()}
pks = {db: primary_keys(s) for db, s in schemas.items()}
with_desc = np.mean([bool(c.description) for s in schemas.values() for c in s.columns])
if with_desc < 0.5:
    console.print(f"[yellow]⚠ only {with_desc:.0%} of train columns have a description: the BIRD description CSVs "
                  f"(train_databases/<db>/database_description/) are missing here. Prompts will lack the column "
                  f"comments that dev prompts have. Run this step where the train databases are.[/yellow]")

oof["key"] = list(zip(oof.table.str.lower(), oof.column.str.lower()))
ranked = {qid: list(g.key) for qid, g in
          oof.sort_values(["question_id", "score_lambdarank", "table", "column"],
                          ascending=[True, False, True, True]).groupby("question_id", sort=False)}

# ---------------------------------------------------------------------------
header("27.1  Check: does every gold query use only columns the schema has?",
       "BIRD train has gold SQL written for a different version of a database (e.g. retail_world's "
       "Shippers.CompanyName). Training on it teaches the model to use columns the prompt never showed.")


def missing_columns(qid: int) -> list[str]:
    """Names step 03 couldn't place that are no column of any table AND no alias defined in the query."""
    lab = labels.loc[qid]
    all_cols = {c.name.lower() for c in schemas[lab.db_id].columns}
    bad = []
    for seen in lab.unresolved:
        name = seen.split(".")[-1]
        defined_as_alias = re.search(rf"\bAS\s+[`\"']?{re.escape(name)}\b", lab.SQL, flags=re.I)
        if name.lower() not in all_cols and not defined_as_alias:
            bad.append(seen)
    return sorted(set(bad))


chk = pd.DataFrame({"question_id": labels.index, "db_id": labels.db_id.values,
                    "missing": [missing_columns(q) for q in labels.index]})
chk["broken"] = chk.missing.apply(bool)
by_db = (chk[chk.broken].groupby("db_id").agg(broken=("question_id", "size"))
         .join(chk.groupby("db_id").size().rename("questions")).sort_values("broken", ascending=False).reset_index())
by_db["share"] = (by_db.broken / by_db.questions).round(3)
print_df(by_db.head(8), f"gold SQL using a column the schema doesn't have: {chk.broken.sum()} of {len(chk):,} questions")
top = pd.Series([m for lst in chk.missing for m in lst]).value_counts().head(8)
print_df(top.rename_axis("column in gold SQL").reset_index(name="times"), "most common missing columns")
if chk.broken.any():
    one = labels.loc[chk[chk.broken & (chk.db_id == by_db.db_id.iloc[0])].question_id.iloc[0]]
    console.print(Panel(f"[dim]{one.SQL}[/dim]\n[red]not in the schema: {', '.join(missing_columns(one.name))}[/red]",
                        title=f"example: question {one.name} ({one.db_id})", expand=False))
broken = set(chk[chk.broken].question_id)
labels = labels.drop(index=sorted(broken))
explain(f"{len(broken)} questions are dropped from training: their gold SQL can't be written from the\n"
        "schema in the prompt. Dev is not filtered; it is scored as BIRD defines it.")

rng = random.Random(config.SEED)
qids = sorted(labels.index)
want_full = set(rng.sample(qids, round(args.full_share * len(qids))))


def clean_sql(sql: str) -> str:
    """Collapse BIRD's newlines and tabs into single spaces: the model learns one-line SQL."""
    return " ".join(str(sql).split()).rstrip(";").strip()


rows = []
for qid in qids:
    lab = labels.loc[qid]
    db, s = lab.db_id, schemas[lab.db_id]
    gold = {tuple(c.split(".", 1)) for c in lab.gold_columns}
    pruned = select_schema(ranked[qid], graphs[db], pks[db], K)["columns"]
    variants = {}
    for cond, keep in (("pruned", pruned), ("full", None)):
        msgs = build_messages(render_schema(s, keep, values), lab.question, lab.evidence, HINTS, VERSION)
        kept = {c.key for c in s.columns} if keep is None else keep
        variants[cond] = {"messages": msgs, "n_columns": len(kept), "covers_all_gold": gold <= kept,
                          "gpt_tokens": sum(est_tokens(m["content"]) for m in msgs)}
    sql = clean_sql(lab.SQL)
    sql_tok = est_tokens(sql)
    wanted = "full" if qid in want_full else "pruned"
    cond = wanted
    if wanted == "full" and (variants["full"]["gpt_tokens"] + sql_tok) * QWEN_PER_GPT_TOKEN > args.max_len:
        cond = "pruned"                                      # too long to train on: keep the question, prune it
    v = variants[cond]
    rows.append({"question_id": int(qid), "db_id": db, "wanted": wanted, "condition": cond, "k": K,
                 "n_columns": v["n_columns"], "n_db_columns": len(s.columns),
                 "covers_all_gold": bool(v["covers_all_gold"]),
                 "prompt_tokens_est": round(v["gpt_tokens"] * QWEN_PER_GPT_TOKEN),
                 "full_tokens_est": round(variants["full"]["gpt_tokens"] * QWEN_PER_GPT_TOKEN),
                 "sql_tokens_est": round(sql_tok * QWEN_PER_GPT_TOKEN),
                 "messages": v["messages"] + [{"role": "assistant", "content": sql}]})
D = pd.DataFrame(rows)
D["total_tokens_est"] = D.prompt_tokens_est + D.sql_tokens_est
too_long = D.total_tokens_est > args.max_len
if too_long.any():
    console.print(f"[yellow]{too_long.sum()} pruned examples are still over {args.max_len} tokens and are dropped.[/yellow]")
    D = D[~too_long].reset_index(drop=True)

# ---------------------------------------------------------------------------
header(f"27.2  The examples ({'with' if HINTS else 'without'} hints, prompt {VERSION}, pruned k = {K})")
summ = (D.groupby("condition")
        .agg(examples=("question_id", "size"), databases=("db_id", "nunique"), avg_columns=("n_columns", "mean"),
             avg_db_columns=("n_db_columns", "mean"), covers_all_gold=("covers_all_gold", "mean"),
             avg_prompt_tokens=("prompt_tokens_est", "mean"), avg_sql_tokens=("sql_tokens_est", "mean"))
        .reindex(["pruned", "full"]).reset_index())
summ["share"] = (summ.examples / summ.examples.sum()).round(3)
print_df(summ.round({"avg_columns": 1, "avg_db_columns": 1, "covers_all_gold": 3, "avg_prompt_tokens": 0,
                     "avg_sql_tokens": 0}), "one example per train question (Qwen tokens, estimated)")
explain(f"covers_all_gold below 1 for 'pruned' is intended: those prompts miss a needed column, as "
        f"~{1 - D[D.condition == 'pruned'].covers_all_gold.mean():.0%}\nof real pruned prompts do. The model "
        "learns to write the best query it can from what it is shown.")

# ---------------------------------------------------------------------------
header("27.3  Prompt lengths")
swapped = D[(D.wanted == "full") & (D.condition == "pruned")]
lens = pd.DataFrame([{"condition": c, "median": int(g.total_tokens_est.median()),
                      "p90": int(g.total_tokens_est.quantile(0.9)), "max": int(g.total_tokens_est.max()),
                      "total (M tokens)": round(g.total_tokens_est.sum() / 1e6, 2)}
                     for c, g in D.groupby("condition")])
print_df(lens, f"prompt + SQL tokens per example (limit {args.max_len})")
console.print(f"full-schema examples over the limit, trained pruned instead: [bold]{len(swapped)}[/bold] "
              f"from {swapped.db_id.nunique()} databases "
              f"({', '.join(swapped.db_id.value_counts().index[:5])}{'…' if swapped.db_id.nunique() > 5 else ''})")
fig, ax = plt.subplots(figsize=(9, 4))
bins = np.logspace(np.log10(max(100, D.total_tokens_est.min())), np.log10(max(D.full_tokens_est.max(), 200)), 50)
ax.hist(D[D.condition == "pruned"].total_tokens_est, bins=bins, histtype="step", lw=2, color="#257de0", label="pruned")
ax.hist(D[D.condition == "full"].total_tokens_est, bins=bins, histtype="step", lw=2, color="#9c9c9c", label="full")
ax.axvline(args.max_len, color="#f47230", ls="--", lw=1.5, label=f"limit {args.max_len}")
ax.set_xscale("log")
ax.set_xlabel("prompt + SQL tokens (Qwen, estimated, log scale)")
ax.set_ylabel("examples")
ax.set_title("Training example length")
ax.legend(fontsize=8)
save_fig(fig, "27_sft_lengths")
explain("Training memory and time grow with sequence length. Full schemas of the largest databases run\n"
        "past the limit; those questions are kept, with the pruned schema instead.")

# ---------------------------------------------------------------------------
header("27.4  Train / validation split, by database")
db_sizes = D.db_id.value_counts()
order = sorted(db_sizes.index)
random.Random(config.SEED + 1).shuffle(order)
val_dbs, n = [], 0
for db in order:
    if n >= args.val_questions:
        break
    if db_sizes[db] <= 0.5 * args.val_questions:               # no single huge database as the whole val set
        val_dbs.append(db)
        n += db_sizes[db]
D["split"] = np.where(D.db_id.isin(val_dbs), "val", "train")
split_summ = (D.groupby("split").agg(examples=("question_id", "size"), databases=("db_id", "nunique"),
                                     full_share=("condition", lambda c: (c == "full").mean()),
                                     covers_all_gold=("covers_all_gold", "mean"),
                                     tokens_M=("total_tokens_est", lambda t: t.sum() / 1e6))
              .round(3).reset_index())
print_df(split_summ, "split")
console.print(f"validation databases: {', '.join(sorted(val_dbs))}")
explain("Validation loss is measured on databases the model never trains on, so it tracks how well the\n"
        "model generalises to new schemas, which is what dev (11 more unseen databases) tests.")

# ---------------------------------------------------------------------------
header("27.5  One training example")
ex = D[(D.split == "train") & (D.condition == "pruned")].sort_values("total_tokens_est").iloc[len(D) // 4]
user = ex.messages[1]["content"]
console.print(Panel(user if len(user) < 3000 else user[:2000] + f"\n[... {len(user) - 2000:,} more characters ...]",
                    title=f"user: question {ex.question_id} ({ex.db_id}), {ex.condition}, {ex.n_columns} columns, "
                          f"covers gold: {ex.covers_all_gold}", expand=False))
console.print(Panel(ex.messages[2]["content"], title="assistant (the only tokens the loss is computed on)",
                    border_style="green", expand=False))

# ---------------------------------------------------------------------------
header("27.6  What goes to Kaggle")
meta_cols = ["question_id", "db_id", "condition", "n_columns", "covers_all_gold", "total_tokens_est"]
for split in ("train", "val"):
    part = D[D.split == split].sample(frac=1, random_state=config.SEED)      # shuffled once, reproducibly
    with open(SFT_DIR / f"sft_{split}.jsonl", "w") as f:
        for r in part.itertuples():
            f.write(json.dumps({**{c: getattr(r, c) for c in meta_cols}, "messages": r.messages},
                               default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
with open(SFT_DIR / "dev_prompts.jsonl", "w") as f:
    for r in dev_prompts.itertuples():
        f.write(json.dumps({"question_id": int(r.question_id), "db_id": r.db_id, "condition": r.condition,
                            "split_set": r.split_set,
                            "messages": [{"role": "system", "content": r.system},
                                         {"role": "user", "content": r.user}]}) + "\n")
for name in KAGGLE_FILES:
    src = config.ROOT / name
    if src.exists():
        shutil.copy(src, SFT_DIR / src.name)
files = pd.DataFrame([{"file": p.name, "MB": round(p.stat().st_size / 1e6, 1),
                       "rows": sum(1 for _ in open(p)) if p.suffix == ".jsonl" else ""}
                      for p in sorted(SFT_DIR.iterdir()) if p.is_file()])
print_df(files, f"{SFT_DIR.relative_to(config.ROOT)}/")
explain("Upload this one folder to Kaggle as a dataset (kaggle.com → Datasets → New dataset, drag the\n"
        "folder in, name it text-to-sql-sft). Then open sft_kaggle.ipynb there: it trains (28) and generates\n"
        "dev answers (29) for the base and the fine-tuned model.")
console.print(f"\n[bold green]✅ {len(D):,} examples ({(D.split == 'train').sum():,} train, {(D.split == 'val').sum():,} val) "
              f"and {len(dev_prompts):,} dev prompts → {SFT_DIR.relative_to(config.ROOT)}/[/bold green]")
