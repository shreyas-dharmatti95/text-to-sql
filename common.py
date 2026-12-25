"""
common.py — shared helpers used by every step.

    1. Finding the BIRD files on disk
    2. Loading questions (question, evidence, gold SQL)
    3. Loading database schemas (tables, columns, keys, descriptions)
    4. Pretty printing (rich tables, panels, SQL highlighting)
    5. Saving figures
    6. Ranking metrics (FullCov@k, Recall@k), reused later for training
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

if os.environ.get("SHOW") != "1":          # SHOW=1 python 01_...py  -> pop-up windows
    matplotlib.use("Agg")                  # default: just save PNGs to outputs/figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

import config

console = Console(width=140)


# ----------------------------------------------------------------------------
# 0. Command-line helper: every script accepts --split dev|train
# ----------------------------------------------------------------------------
def parse_args(description: str, extra=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--split", default=config.DEFAULT_SPLIT, help="BIRD split: dev or train")
    p.add_argument("--no-evidence", action="store_true",
                   help="pretend BIRD's evidence hints don't exist (realistic users don't write them); "
                        "feature/score files get a _noev suffix")
    if extra:
        extra(p)
    args = p.parse_args()
    # tag = name used for evidence-dependent outputs: "dev" or "dev_noev"
    args.tag = args.split + ("_noev" if args.no_evidence else "")
    return args


def header(title: str, subtitle: str = ""):
    """Big section banner so the terminal output reads like a walkthrough."""
    console.rule(f"[bold cyan]{title}")
    if subtitle:
        console.print(f"[dim]{subtitle}[/dim]\n")


def explain(text: str):
    """A short 'what does this mean' note printed under a result."""
    console.print(Panel(text, title="what this means", border_style="green", expand=False))


# ----------------------------------------------------------------------------
# 1. Finding the files
# ----------------------------------------------------------------------------
@dataclass
class SplitPaths:
    questions: Path      # dev.json / train.json
    tables: Path         # dev_tables.json / train_tables.json
    databases: Path      # dev_databases/ / train_databases/


def _find(root: Path, name: str, is_dir: bool = False) -> Path | None:
    for p in root.rglob(name):
        if "__MACOSX" in p.parts:
            continue
        if p.is_dir() == is_dir:
            return p
    return None


def find_split(split: str) -> SplitPaths:
    q = _find(config.DATA_DIR, f"{split}.json")
    t = _find(config.DATA_DIR, f"{split}_tables.json")
    d = _find(config.DATA_DIR, f"{split}_databases", is_dir=True)
    missing = [n for n, v in [(f"{split}.json", q), (f"{split}_tables.json", t),
                              (f"{split}_databases/", d)] if v is None]
    if missing:
        console.print(f"[red]Could not find {missing} under {config.DATA_DIR}[/red]")
        console.print("Run [bold]bash 00_download_bird.sh[/bold] first.")
        raise SystemExit(1)
    # Some downloads nest one more folder: dev_databases/dev_databases/<db>
    inner = d / d.name
    if inner.is_dir():
        d = inner
    return SplitPaths(q, t, d)


# ----------------------------------------------------------------------------
# 2. Questions
# ----------------------------------------------------------------------------
def load_questions(split: str) -> pd.DataFrame:
    """One row per question: question_id, db_id, question, evidence, SQL, difficulty."""
    paths = find_split(split)
    rows = json.loads(paths.questions.read_text())
    df = pd.DataFrame(rows)
    if "question_id" not in df:                  # train.json has no ids
        df["question_id"] = range(len(df))
    if "difficulty" not in df:                   # train.json has no difficulty
        df["difficulty"] = "unknown"
    df["evidence"] = df.get("evidence", "").fillna("")
    return df[["question_id", "db_id", "question", "evidence", "SQL", "difficulty"]]


# ----------------------------------------------------------------------------
# 3. Schemas
# ----------------------------------------------------------------------------
@dataclass
class Column:
    table: str
    name: str
    type: str
    is_pk: bool = False
    fk_to: tuple[str, str] | None = None      # (other_table, other_column) if this is a foreign key
    description: str = ""
    value_description: str = ""
    expanded_name: str = ""        # BIRD's readable name, e.g. A3 → "region"

    @property
    def key(self) -> tuple[str, str]:
        """Lower-cased (table, column): the ID we use everywhere for matching."""
        return (self.table.lower(), self.name.lower())


@dataclass
class Schema:
    db_id: str
    columns: list[Column] = field(default_factory=list)
    foreign_keys: list[tuple[str, str, str, str]] = field(default_factory=list)  # (t1, c1, t2, c2)
    db_path: Path | None = None

    @property
    def tables(self) -> list[str]:
        seen = []
        for c in self.columns:
            if c.table not in seen:
                seen.append(c.table)
        return seen

    def columns_of(self, table: str) -> list[Column]:
        return [c for c in self.columns if c.table.lower() == table.lower()]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "db_id": self.db_id, "table": c.table, "column": c.name, "type": c.type,
            "is_pk": c.is_pk, "is_fk": c.fk_to is not None,
            "expanded_name": c.expanded_name,
            "description": c.description, "value_description": c.value_description,
        } for c in self.columns])


def _read_csv_any_encoding(path: Path) -> pd.DataFrame:
    # BIRD's description CSVs are not all UTF-8
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.DataFrame()


def _clean(x) -> str:
    return "" if pd.isna(x) else str(x).strip()


def load_descriptions(db_dir: Path) -> dict[tuple[str, str], tuple[str, str, str]]:
    """(table, column) lower-cased -> (column_description, value_description, expanded_name)."""
    out = {}
    desc_dir = db_dir / "database_description"
    if not desc_dir.is_dir():
        return out
    for csv in desc_dir.glob("*.csv"):
        df = _read_csv_any_encoding(csv)
        if df.empty or "original_column_name" not in df:
            continue
        table = csv.stem.lower()
        for _, r in df.iterrows():
            col = _clean(r.get("original_column_name")).lower()
            desc = _clean(r.get("column_description")) or _clean(r.get("column_name"))
            # Some BIRD CSVs have a trailing comma, which pushes text into an extra
            # "Unnamed: N" column (e.g. financial/account.csv 'frequency'). Keep that text.
            spill = [_clean(r[c]) for c in df.columns if str(c).startswith("Unnamed")]
            value_desc = " ".join(x for x in [_clean(r.get("value_description"))] + spill if x)
            out[(table, col)] = (desc, value_desc, _clean(r.get("column_name")))
    return out


def load_schemas(split: str, with_descriptions: bool = True) -> dict[str, Schema]:
    """db_id -> Schema, built from <split>_tables.json plus the description CSVs."""
    paths = find_split(split)
    schemas = {}
    for entry in json.loads(paths.tables.read_text()):
        db_id = entry["db_id"]
        tables = entry["table_names_original"]
        cols_raw = entry["column_names_original"]       # [[table_idx, name], ...]; index 0 is "*"
        types = entry["column_types"]

        # Primary keys can be ints or lists (composite keys)
        pk_idx = set()
        for pk in entry.get("primary_keys", []):
            pk_idx.update(pk if isinstance(pk, list) else [pk])

        cols = []
        for i, (t_idx, name) in enumerate(cols_raw):
            if t_idx < 0:          # the special "*" column
                cols.append(None)
                continue
            cols.append(Column(table=tables[t_idx], name=name, type=types[i], is_pk=i in pk_idx))

        fks = []
        for a, b in entry.get("foreign_keys", []):
            ca, cb = cols[a], cols[b]
            if ca is None or cb is None:
                continue
            ca.fk_to = (cb.table, cb.name)
            fks.append((ca.table, ca.name, cb.table, cb.name))

        db_dir = paths.databases / db_id
        schema = Schema(db_id=db_id, columns=[c for c in cols if c is not None],
                        foreign_keys=fks, db_path=db_dir / f"{db_id}.sqlite")
        if with_descriptions:
            descs = load_descriptions(db_dir)
            for c in schema.columns:
                c.description, c.value_description, c.expanded_name = descs.get(c.key, ("", "", ""))
        schemas[db_id] = schema
    return schemas


def sample_rows(schema: Schema, table: str, n: int = 3) -> pd.DataFrame:
    """Peek at real data: the first n rows of a table."""
    if schema.db_path is None or not schema.db_path.exists():
        return pd.DataFrame()
    with sqlite3.connect(f"file:{schema.db_path}?mode=ro", uri=True) as con:
        return pd.read_sql_query(f'SELECT * FROM "{table}" LIMIT {n}', con)


# ----------------------------------------------------------------------------
# 4. Pretty printing
# ----------------------------------------------------------------------------
def print_df(df: pd.DataFrame, title: str = "", max_rows: int = 20, max_width: int = 50,
             highlight_col: str | None = None):
    """Print a DataFrame as a rich table. Rows where highlight_col is truthy are shown in green."""
    t = Table(title=title, show_lines=False, header_style="bold magenta")
    for c in df.columns:
        t.add_column(str(c), overflow="fold", max_width=max_width)
    for r in df.head(max_rows).to_dict("records"):     # records keep each column's own dtype
        style = "bold green" if highlight_col and bool(r[highlight_col]) else None
        t.add_row(*[str(v)[:max_width] for v in r.values()], style=style)
    console.print(t)
    if len(df) > max_rows:
        console.print(f"[dim]... {len(df) - max_rows} more rows[/dim]")


def print_sql(sql: str, title: str = "gold SQL"):
    console.print(Panel(Syntax(sql, "sql", word_wrap=True, theme="monokai"),
                        title=title, expand=False))


def print_schema(schema: Schema, highlight: set[tuple[str, str]] | None = None,
                 show_descriptions: bool = True, max_cols_per_table: int = 40):
    """Print every table of a database. Columns in `highlight` (lower-cased keys) are green."""
    highlight = highlight or set()
    for table in schema.tables:
        t = Table(title=f"[bold]{table}[/bold]", header_style="bold magenta",
                  title_justify="left", show_lines=False)
        t.add_column("column")
        t.add_column("type")
        t.add_column("key")
        if show_descriptions:
            t.add_column("description", overflow="fold", max_width=60)
        for c in schema.columns_of(table)[:max_cols_per_table]:
            key = "PK" if c.is_pk else ""
            if c.fk_to:
                key += f" FK→{c.fk_to[0]}.{c.fk_to[1]}"
            row = [c.name, c.type, key.strip()]
            if show_descriptions:
                row.append(c.description[:120])
            t.add_row(*row, style="bold green" if c.key in highlight else None)
        console.print(t)


# ----------------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------------
def save_fig(fig, name: str):
    path = config.FIG_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    console.print(f"[blue]📊 saved figure → {path.relative_to(config.ROOT)}[/blue]")
    if os.environ.get("SHOW") == "1":
        plt.show()
    plt.close(fig)


def seed_everything():
    random.seed(config.SEED)
    np.random.seed(config.SEED)


# ----------------------------------------------------------------------------
# 6. Ranking metrics. Defined now so you can see them on a random baseline;
#    reused unchanged when we train the real ranker.
# ----------------------------------------------------------------------------
def full_coverage_at_k(ranked: list[tuple[str, str]], gold: set[tuple[str, str]], k: int) -> float:
    """1.0 if ALL gold columns are inside the top-k, else 0.0 (missing even one is fatal)."""
    return float(gold.issubset(set(ranked[:k]))) if gold else 1.0


def recall_at_k(ranked: list[tuple[str, str]], gold: set[tuple[str, str]], k: int) -> float:
    """Fraction of gold columns that made it into the top-k."""
    return len(gold & set(ranked[:k])) / len(gold) if gold else 1.0


def evaluate_ranking(cand: pd.DataFrame, score_col: str, ks: list[int],
                     gold: str = "any", seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """
    Rank each question's candidate columns by `score_col` (higher = more relevant) and
    measure how well the gold columns are covered.

    gold = "any"     → every gold column counts (label_graded >= 1)
    gold = "content" → only content columns count (label_graded == 2); join keys are
                       left to the foreign-key fill step

    Ties are broken randomly (seeded), so a constant score behaves like a random ranker.
    Questions with no gold columns of the requested kind are skipped.

    Returns
      table  : one row per k with FullCov@k, Recall@k, avg columns shown
      needed : per question, the k needed to cover ALL its gold columns
               (= the rank of its worst-ranked gold column)
    """
    lab = "label_graded" if "label_graded" in cand else "label"
    df = cand[["question_id", score_col, lab]].copy()
    df["_tie"] = np.random.default_rng(seed).random(len(df))
    df = df.sort_values(["question_id", score_col, "_tie"], ascending=[True, False, True])
    df["rank"] = df.groupby("question_id", sort=False).cumcount() + 1
    group_size = df.groupby("question_id").size()

    threshold = 2 if (gold == "content" and lab == "label_graded") else 1
    golds = df[df[lab] >= threshold]
    needed = golds.groupby("question_id")["rank"].max()          # k needed for full coverage
    sizes = group_size.loc[needed.index]

    rows = []
    for k in ks:
        rows.append({
            "k": k,
            "FullCov@k": round(float((needed <= k).mean()), 3),
            "Recall@k": round(float((golds["rank"] <= k).groupby(golds.question_id).mean().mean()), 3),
            "avg columns shown": round(float(np.minimum(k, sizes).mean()), 1),
        })
    return pd.DataFrame(rows), needed


# ----------------------------------------------------------------------------
# 7. Training-table helpers (used by 09+)
# ----------------------------------------------------------------------------
FEATURE_FILE_ORDER = {"feat_bm25": 0, "feat_values": 1, "feat_table": 2, "feat_answer": 3}  # 06, 07, 08, 08b
ID_COLS = ["question_id", "db_id", "table", "column", "type"]
LABEL_COLS = ["label", "label_graded", "table_label"]


def load_training_table(split: str, tag: str | None = None) -> tuple[pd.DataFrame, dict]:
    """
    candidates + folds + every feat_*_<tag>.parquet, sorted by question (groups contiguous).
    tag defaults to the split ("dev"); use "dev_noev" for the no-evidence features.
    Returns (table, feature_groups) where feature_groups = {"keys": [...], "feat_bm25": [...], ...}.
    """
    tag = tag or split
    keys = ["question_id", "table", "column"]
    df = pd.read_parquet(config.TABLE_DIR / f"candidates_{split}.parquet")
    df = df.merge(pd.read_parquet(config.TABLE_DIR / f"folds_{split}.parquet")[["question_id", "fold"]],
                  on="question_id")
    groups = {"keys": ["is_pk", "is_fk"]}
    files = sorted(config.TABLE_DIR.glob(f"feat_*_{tag}.parquet"),
                   key=lambda p: (FEATURE_FILE_ORDER.get(p.stem.replace(f"_{tag}", ""), 9), p.name))
    if not files:
        raise FileNotFoundError(f"no feat_*_{tag}.parquet files: run steps 06–08"
                                + (" with --no-evidence" if tag.endswith("_noev") else ""))
    for f in files:
        feats = pd.read_parquet(f)
        groups[f.stem.replace(f"_{tag}", "")] = [c for c in feats.columns if c not in keys]
        df = df.merge(feats, on=keys, how="left")
    df = df.sort_values(["question_id", "table", "column"]).reset_index(drop=True)
    return df, groups


def ndcg_at_k(cand: pd.DataFrame, score_col: str, k: int = 10, seed: int = 0) -> float:
    """
    Mean NDCG@k over questions, with gain = 2^label_graded − 1 (content 3, join-only 1, unused 0),
    the same definition LambdaRank optimises. Ties broken randomly (seeded).
    """
    df = cand[["question_id", score_col, "label_graded"]].copy()
    df["_tie"] = np.random.default_rng(seed).random(len(df))
    df["gain"] = 2.0 ** df.label_graded - 1
    df = df.sort_values(["question_id", score_col, "_tie"], ascending=[True, False, True])
    df["pos"] = df.groupby("question_id", sort=False).cumcount() + 1
    df["disc"] = np.where(df.pos <= k, 1.0 / np.log2(df.pos + 1), 0.0)
    dcg = (df.gain * df.disc).groupby(df.question_id).sum()
    ideal = df.sort_values(["question_id", "gain"], ascending=[True, False])
    ideal["pos"] = ideal.groupby("question_id", sort=False).cumcount() + 1
    ideal["disc"] = np.where(ideal.pos <= k, 1.0 / np.log2(ideal.pos + 1), 0.0)
    idcg = (ideal.gain * ideal.disc).groupby(ideal.question_id).sum()
    ok = idcg > 0
    return float((dcg[ok] / idcg[ok]).mean())
