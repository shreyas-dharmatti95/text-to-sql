"""
ranker.py — the cross-validated training procedure, shared by 09 (main model) and 11 (ablations),
so every experiment is trained in exactly the same way.

    for each fold (whole databases held out):
        split the TRAINING folds by database → inner-train + inner-validation (for early stopping)
        fit on inner-train, stop when NDCG@10 (ranker) / logloss (pointwise) on inner-validation stalls
        refit on ALL training folds with that number of trees
        score the held-out fold                                     → out-of-fold (OOF) scores
"""
from __future__ import annotations

import inspect
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import config

# Kept modest on purpose: ~1,200 training questions per fold is small.
RANKER_PARAMS = dict(
    objective="lambdarank",
    label_gain=[0, 1, 3],                 # gain(y) = 2^y − 1: content 3, join-only 1, unused 0
    lambdarank_truncation_level=20,       # only pairs within the top ~20 get pushed
    learning_rate=0.05,
    n_estimators=2000,                    # upper bound; early stopping picks the real number
    num_leaves=15,
    min_child_samples=30,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    reg_lambda=1.0,
    random_state=config.SEED,
    deterministic=True,                   # same data + settings → same model (on the same machine/version)
    force_row_wise=True,                  # required for deterministic mode; also fine for our data shape
    verbose=-1,
)
POINTWISE_PARAMS = {**{k: v for k, v in RANKER_PARAMS.items()
                       if k not in ("objective", "label_gain", "lambdarank_truncation_level")},
                    "objective": "binary"}
EARLY_STOP = 100          # stop if the inner-validation metric hasn't improved for this many trees
INNER_VAL_SHARE = 0.2     # share of training DATABASES used for early stopping


# LightGBM ≥ 4.7 renamed eval_set=[(X, y)] to eval_X=(X,), eval_y=(y,). Support both.
_NEW_EVAL_API = "eval_X" in inspect.signature(lgb.LGBMRanker.fit).parameters


def _eval_kwargs(X, y) -> dict:
    return {"eval_X": (X,), "eval_y": (y,)} if _NEW_EVAL_API else {"eval_set": [(X, y)]}


def group_sizes(frame: pd.DataFrame) -> np.ndarray:
    """Rows per question, in the order the questions appear (frame must be sorted by question)."""
    return frame.groupby("question_id", sort=False).size().to_numpy()


def cv_train(df: pd.DataFrame, features: list[str], kind: str = "lambdarank",
             save_models_as: str | None = None,
             params_override: dict | None = None) -> tuple[pd.Series, list[dict], list[pd.Series], dict]:
    """
    Cross-validated training over df.fold.

    kind: "lambdarank" (LGBMRanker on label_graded) or "pointwise" (LGBMClassifier on label > 0)
    Returns
      scores       : out-of-fold score for every row of df (index aligned with df)
      fold_info    : one dict per fold (databases, trees, time)
      importances  : gain importance per fold (Series indexed by feature)
      curves       : fold → inner-validation metric per tree (lambdarank only)
    params_override: e.g. {"random_state": 7} to change settings for one experiment
    """
    rp = {**RANKER_PARAMS, **(params_override or {})}
    pp = {**POINTWISE_PARAMS, **(params_override or {})}
    scores = pd.Series(np.nan, index=df.index)
    fold_info, importances, curves = [], [], {}
    for fold in sorted(df.fold.unique()):
        t0 = time.time()
        train, test = df[df.fold != fold], df[df.fold == fold]
        gss = GroupShuffleSplit(n_splits=1, test_size=INNER_VAL_SHARE, random_state=config.SEED + int(fold))
        in_idx, val_idx = next(gss.split(train, groups=train.db_id))
        inner, val = train.iloc[in_idx], train.iloc[val_idx]

        if kind == "lambdarank":
            probe = lgb.LGBMRanker(**rp)
            probe.fit(inner[features], inner.label_graded, group=group_sizes(inner),
                      **_eval_kwargs(val[features], val.label_graded), eval_group=[group_sizes(val)],
                      eval_at=[10], callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
            best = probe.best_iteration_ or rp["n_estimators"]
            curves[fold] = probe.evals_result_["valid_0"]["ndcg@10"]
            model = lgb.LGBMRanker(**{**rp, "n_estimators": best})
            model.fit(train[features], train.label_graded, group=group_sizes(train))
            scores.loc[test.index] = model.predict(test[features])
        elif kind == "pointwise":
            y_in, y_val = (inner.label_graded > 0).astype(int), (val.label_graded > 0).astype(int)
            probe = lgb.LGBMClassifier(**pp)
            probe.fit(inner[features], y_in, **_eval_kwargs(val[features], y_val),
                      callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
            best = probe.best_iteration_ or pp["n_estimators"]
            model = lgb.LGBMClassifier(**{**pp, "n_estimators": best})
            model.fit(train[features], (train.label_graded > 0).astype(int))
            scores.loc[test.index] = model.predict_proba(test[features])[:, 1]
        else:
            raise ValueError(kind)

        if save_models_as:
            model.booster_.save_model(save_models_as.format(fold=fold))
        importances.append(pd.Series(model.booster_.feature_importance("gain"), index=features, name=fold))
        fold_info.append({"fold": int(fold), "train qs": train.question_id.nunique(),
                          "early-stop DBs": ", ".join(sorted(val.db_id.unique())),
                          "held-out DBs": ", ".join(sorted(test.db_id.unique())),
                          "trees": best, "secs": round(time.time() - t0, 1), "_test_index": test.index})
    assert scores.notna().all(), "every row should have an out-of-fold score"
    return scores, fold_info, importances, curves


def fit_final(df: pd.DataFrame, features: list[str], params_override: dict | None = None,
              seed: int = config.SEED) -> tuple[lgb.LGBMRanker, int, list[float]]:
    """
    One LambdaRank model on ALL of df (used by step 15: train on BIRD train, test on dev).
    Same recipe as one CV round: pick the number of trees by early stopping on 20% of df's
    DATABASES, then refit on everything with that many trees.
    Returns (model, number of trees, inner-validation NDCG@10 per tree).
    """
    rp = {**RANKER_PARAMS, "random_state": seed, **(params_override or {})}
    df = df.sort_values(["question_id", "table", "column"])
    gss = GroupShuffleSplit(n_splits=1, test_size=INNER_VAL_SHARE, random_state=seed)
    in_idx, val_idx = next(gss.split(df, groups=df.db_id))
    inner, val = df.iloc[in_idx], df.iloc[val_idx]
    probe = lgb.LGBMRanker(**rp)
    probe.fit(inner[features], inner.label_graded, group=group_sizes(inner),
              **_eval_kwargs(val[features], val.label_graded), eval_group=[group_sizes(val)],
              eval_at=[10], callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    best = probe.best_iteration_ or rp["n_estimators"]
    curve = probe.evals_result_["valid_0"]["ndcg@10"]
    model = lgb.LGBMRanker(**{**rp, "n_estimators": best})
    model.fit(df[features], df.label_graded, group=group_sizes(df))
    return model, best, curve
