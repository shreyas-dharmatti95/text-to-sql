"""
STEP 5 — Make leakage-free folds, and preview exactly what the model will be fed.

Rule: a database is EITHER in training OR in validation, never both.
Why: if 'california_schools' questions appear on both sides, the model memorises
"the answer is usually schools.County" and looks great, then fails on new databases.

We use GroupKFold with groups = db_id, show what a naive random split would have
leaked, and print the (X, y, group) arrays LightGBM will receive.
No training happens here.

Run:  python 05_make_splits.py           (needs steps 3 and 4 first)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

import config
from common import console, explain, header, parse_args, print_df, save_fig, seed_everything

args = parse_args("Make database-grouped CV folds")
seed_everything()

cand_path = config.TABLE_DIR / f"candidates_{args.split}.parquet"
if not cand_path.exists():
    console.print(f"[red]Missing {cand_path}. Run 04_build_candidates.py first.[/red]")
    raise SystemExit(1)
cand = pd.read_parquet(cand_path)
questions = cand[["question_id", "db_id"]].drop_duplicates().reset_index(drop=True)
n_dbs = questions.db_id.nunique()
n_folds = min(config.N_FOLDS, n_dbs)

# ---------------------------------------------------------------------------
header("5.1  What a NAIVE random split would do (the leak)")
leaks = []
for i, (tr, va) in enumerate(KFold(n_folds, shuffle=True, random_state=config.SEED).split(questions)):
    shared = set(questions.db_id.iloc[tr]) & set(questions.db_id.iloc[va])
    leaks.append({"fold": i, "val databases": questions.db_id.iloc[va].nunique(),
                  "of which ALSO in train": len(shared)})
print_df(pd.DataFrame(leaks), "random KFold over questions")
explain("Every validation database is also in training: the model would be tested on\n"
        "schemas it has already seen. Scores would look much better than reality.")

# ---------------------------------------------------------------------------
header(f"5.2  GroupKFold by database ({n_folds} folds)")
questions["fold"] = -1
for i, (_, va) in enumerate(GroupKFold(n_splits=n_folds).split(questions, groups=questions.db_id)):
    questions.loc[va, "fold"] = i

fold_rows = []
for f in range(n_folds):
    q_f = questions[questions.fold == f]
    c_f = cand[cand.question_id.isin(q_f.question_id)]
    fold_rows.append({"fold": f, "databases": ", ".join(sorted(q_f.db_id.unique())),
                      "questions": len(q_f), "candidate rows": len(c_f),
                      "positives": int(c_f.label.sum())})
folds = pd.DataFrame(fold_rows)
print_df(folds, "which databases sit in which fold", max_width=70)

# Leakage check: must be zero
for f in range(n_folds):
    tr_dbs = set(questions[questions.fold != f].db_id)
    va_dbs = set(questions[questions.fold == f].db_id)
    assert not (tr_dbs & va_dbs), f"leak in fold {f}: {tr_dbs & va_dbs}"
console.print("[bold green]✓ leakage check passed: no database is in both train and validation[/bold green]")

fig, ax = plt.subplots(figsize=(9, 4))
pivot = questions.groupby(["fold", "db_id"]).size().unstack(fill_value=0)
pivot.plot.bar(stacked=True, ax=ax, colormap="tab20", width=0.7, legend=False, rot=0)
ax.set_ylim(0, pivot.sum(axis=1).max() * 1.15)
ax.set_ylabel("questions")
ax.set_title("Questions per fold, coloured by database (each colour lives in ONE fold)")
for i, total in enumerate(pivot.sum(axis=1)):
    ax.text(i, total + 2, str(total), ha="center", fontsize=9)
save_fig(fig, f"05_folds_{args.split}")
explain("Folds have unequal sizes because whole databases move together. That's the price\n"
        "of an honest split, and it's why we report the spread across folds, not just the mean.")

# ---------------------------------------------------------------------------
header("5.3  Preview: exactly what LightGBM will receive (fold 0 as validation)")
cand = cand.merge(questions[["question_id", "fold"]], on="question_id")
# Rows MUST be sorted by group so that group sizes line up with consecutive rows
cand = cand.sort_values(["question_id", "table", "column"]).reset_index(drop=True)
train = cand[cand.fold != 0]
valid = cand[cand.fold == 0]

# Feature files from 06+ are merged in if they exist (keyed by question_id, table, column)
feature_cols = ["is_pk", "is_fk"]
for feat_file in sorted(config.TABLE_DIR.glob(f"feat_*_{args.split}.parquet")):
    feats = pd.read_parquet(feat_file)
    new = [c for c in feats.columns if c not in ("question_id", "table", "column")]
    train = train.merge(feats, on=["question_id", "table", "column"], how="left")
    feature_cols += new
    console.print(f"merged {len(new)} features from {feat_file.name}")
y_col = "label_graded" if "label_graded" in train else "label"
X_tr, y_tr = train[feature_cols].to_numpy(), train[y_col].to_numpy()
g_tr = train.groupby("question_id", sort=False).size().to_numpy()

shapes = pd.DataFrame([
    {"array": "X_train", "shape": str(X_tr.shape), "meaning": "one row per (question, column); one col per feature"},
    {"array": "y_train", "shape": str(y_tr.shape), "meaning": f"{y_col}: 2 = content, 1 = join-only, 0 = unused"},
    {"array": "group_train", "shape": str(g_tr.shape), "meaning": "rows per question, in order"},
    {"array": "sum(group_train)", "shape": str(int(g_tr.sum())), "meaning": "must equal len(X_train)"},
])
print_df(shapes, "training arrays (fold 0 held out)", max_width=60)
assert g_tr.sum() == len(X_tr)
console.print(f"first 10 group sizes: {g_tr[:10].tolist()}")
first = train[train.question_id == train.question_id.iloc[0]]
print_df(first[["table", "column"] + feature_cols[:8] + [y_col]].round(2).sort_values(y_col, ascending=False).head(8),
         f"first group in X_train / y_train (question {first.question_id.iloc[0]}, top rows by label)",
         max_width=14, highlight_col=y_col)
console.print("[dim]→ the first group_train[0] rows are question #1's columns, the next "
              "group_train[1] rows are question #2's, and so on.[/dim]")
explain(f"This (X, y, group) triple is all LGBMRanker.fit() needs. X now has {len(feature_cols)} features.\n"
        "Every new feature script (06, 07, ...) saves a feat_*.parquet file that gets merged\n"
        "here automatically; the plumbing stays the same.")

# ---------------------------------------------------------------------------
out_path = config.TABLE_DIR / f"folds_{args.split}.parquet"
questions.to_parquet(out_path, index=False)
console.print(f"\n[bold green]✅ saved folds → {out_path.relative_to(config.ROOT)}[/bold green]")
console.print("[dim]Later: train on BIRD train (folds for tuning), test once on BIRD dev.[/dim]")
