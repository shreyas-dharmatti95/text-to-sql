"""
value_index.py — which VALUES each column holds, and which question phrases match them.

BM25 reads names and descriptions. But many questions mention data, not schema:
"Lewis Hamilton", "east Bohemia", "2019", 'POPLATEK PO OBRATU'. This module

  1. reads the distinct values of every column from the SQLite file (once, cached)
  2. pulls candidate phrases, quoted strings and numbers out of a question / evidence
  3. looks the phrases up in an index  value → {columns that contain it}
"""
from __future__ import annotations

import pickle
import re
import sqlite3
import time
from dataclasses import dataclass, field

import config
from text_features import STOP_WORDS

MAX_DISTINCT = 10_000      # read at most this many distinct values per column
MAX_VALUE_CHARS = 60       # longer strings are free text (post bodies, comments), not entity values
MAX_PHRASE_WORDS = 6       # longest question phrase we try to match ("San Marino Grand Prix" = 4)
DATE_RE = re.compile(r"^(\d{4})-\d{2}(-\d{2})?")


# ---------------------------------------------------------------------------
# 1. What one column contains
# ---------------------------------------------------------------------------
@dataclass
class ColumnValues:
    table: str
    column: str
    n_distinct: int = 0                 # distinct non-null values read (≤ MAX_DISTINCT)
    truncated: bool = False             # True if the column has MORE distinct values than we read
    text_values: set = field(default_factory=set)    # normalised short strings
    n_long: int = 0                     # values skipped because they're long free text
    num_values: set = field(default_factory=set)     # values that are numbers
    num_min: float | None = None
    num_max: float | None = None
    date_years: set = field(default_factory=set)     # years seen in date-like strings ('2019-03-01' → 2019)
    samples: list = field(default_factory=list)      # a few raw values, for printing

    @property
    def is_numeric(self) -> bool:
        return self.n_distinct > 0 and len(self.num_values) >= 0.9 * self.n_distinct

    @property
    def is_long_text(self) -> bool:
        return self.n_long > 0 and self.n_long >= 0.5 * self.n_distinct


def normalize_value(v) -> str:
    """'  East  Bohemia ' → 'east bohemia'"""
    return re.sub(r"\s+", " ", str(v)).strip().strip("'\"`").lower()


def _as_number(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    try:
        return float(str(v).strip())
    except ValueError:
        return None


def read_column_values(con: sqlite3.Connection, table: str, column: str) -> ColumnValues:
    cv = ColumnValues(table=table, column=column)
    rows = con.execute(f'SELECT DISTINCT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL '
                       f'LIMIT {MAX_DISTINCT + 1}').fetchall()
    cv.truncated = len(rows) > MAX_DISTINCT
    rows = rows[:MAX_DISTINCT]
    cv.n_distinct = len(rows)
    for (v,) in rows:
        if isinstance(v, bytes):
            continue
        if len(cv.samples) < 5:
            cv.samples.append(v)
        num = _as_number(v)
        if num is not None:
            cv.num_values.add(num)
        s = str(v)
        if len(s) > MAX_VALUE_CHARS:
            cv.n_long += 1
            continue
        cv.text_values.add(normalize_value(s))
        m = DATE_RE.match(s)
        if m:
            cv.date_years.add(int(m.group(1)))
    if cv.num_values:
        cv.num_min, cv.num_max = min(cv.num_values), max(cv.num_values)
    return cv


def read_database_values(schema) -> dict:
    """{(table_lower, column_lower): ColumnValues} for one database."""
    out = {}
    with sqlite3.connect(f"file:{schema.db_path}?mode=ro", uri=True) as con:
        con.text_factory = lambda b: b.decode("utf-8", errors="replace")
        for c in schema.columns:
            try:
                out[c.key] = read_column_values(con, c.table, c.name)
            except sqlite3.Error:
                out[c.key] = ColumnValues(table=c.table, column=c.name)
    return out


def load_values(split: str, schemas: dict, log=print) -> dict:
    """{db_id: {column_key: ColumnValues}}, cached in outputs/data/values_<split>.pkl."""
    cache = config.TABLE_DIR / f"values_{split}.pkl"
    values = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    todo = [d for d in schemas if d not in values]
    for db_id in todo:
        s = schemas[db_id]
        if s.db_path is None or not s.db_path.exists():
            log(f"  ⚠ {db_id}: SQLite file not found, value features will be 0 for it")
            continue
        t0 = time.time()
        values[db_id] = read_database_values(s)
        log(f"  read values of {db_id:28s} {len(s.columns):4d} columns in {time.time() - t0:5.1f}s")
    if todo:
        cache.write_bytes(pickle.dumps(values))
    return values


# ---------------------------------------------------------------------------
# 2. Phrase index:  normalised value → columns containing it
# ---------------------------------------------------------------------------
def build_phrase_index(db_values: dict) -> dict:
    index = {}
    for key, cv in db_values.items():
        for v in cv.text_values:
            if v and not v.replace(".", "", 1).lstrip("-").isdigit():   # numbers are matched separately
                index.setdefault(v, set()).add(key)
    return index


# ---------------------------------------------------------------------------
# 3. What a question / evidence offers to match
# ---------------------------------------------------------------------------
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[.'\-][A-Za-z0-9]+)*")
QUOTED_RE = re.compile(r"""(?:^|[\s=(,:])(?:'([^']+)'|"([^"]+)"|`([^`]+)`)""")
NUMBER_RE = re.compile(r"(?<![A-Za-z])-?\d+(?:\.\d+)?(?![A-Za-z])")


def query_phrases(text: str, max_n: int = MAX_PHRASE_WORDS) -> list[str]:
    """All 1..max_n word phrases, lower-cased. Single stop words and pure numbers are skipped."""
    words = WORD_RE.findall(text or "")
    out = []
    for n in range(1, max_n + 1):
        for i in range(len(words) - n + 1):
            gram = words[i:i + n]
            if n == 1 and (gram[0].lower() in STOP_WORDS or len(gram[0]) < 2):
                continue
            phrase = " ".join(gram).lower()
            if phrase.replace(".", "", 1).lstrip("-").isdigit():
                continue
            out.append(phrase)
    return list(dict.fromkeys(out))


def quoted_strings(text: str) -> list[str]:
    """'POPLATEK PO OBRATU' and "east Bohemia" from evidence like  x = 'POPLATEK PO OBRATU'."""
    return [normalize_value(next(g for g in m if g)) for m in QUOTED_RE.findall(text or "")]


def numbers(text: str) -> list[float]:
    return [float(x) for x in NUMBER_RE.findall(text or "")]


# ---------------------------------------------------------------------------
# 4. Match one question against one database
# ---------------------------------------------------------------------------
def match_question(question: str, evidence: str, db_values: dict, phrase_index: dict) -> dict:
    """
    Returns {column_key: {feature: value, ..., "_why": [human-readable reasons]}} for columns
    with at least one match. Columns not in the dict have all features = 0.
    """
    hits: dict = {}

    def h(key):
        return hits.setdefault(key, {"val_q_exact": 0, "val_q_words": 0, "val_q_spec": 0.0, "val_q_n": 0,
                                     "val_ev_exact": 0, "val_quoted": 0, "num_exact": 0, "num_spec": 0.0,
                                     "num_in_range": 0, "year_in_dates": 0, "_why": []})

    for source, text in (("q", question), ("ev", evidence)):
        for p in query_phrases(text):
            cols = phrase_index.get(p)
            if not cols:
                continue
            spec = 1.0 / len(cols)                   # 1 = only this column has the value
            for key in cols:
                f = h(key)
                if source == "q":
                    f["val_q_exact"] = 1
                    f["val_q_words"] = max(f["val_q_words"], len(p.split()))
                    f["val_q_spec"] = max(f["val_q_spec"], spec)
                    f["val_q_n"] += 1
                else:
                    f["val_ev_exact"] = 1
                f["_why"].append(f"{source}: '{p}'")

    for q in quoted_strings(question) + quoted_strings(evidence):
        for key in phrase_index.get(q, ()):
            h(key)["val_quoted"] = 1
            h(key)["_why"].append(f"quoted: '{q}'")

    nums = list(dict.fromkeys(numbers(question) + numbers(evidence)))
    # how many columns contain each number exactly? ("2" is in dozens of id columns, "2006" in few)
    n_cols_with = {x: sum(x in cv.num_values for cv in db_values.values()) for x in nums}
    for key, cv in db_values.items():
        for x in nums:
            if x in cv.num_values:
                f = h(key)
                f["num_exact"] = 1
                f["num_spec"] = max(f["num_spec"], 1.0 / n_cols_with[x])
                f["_why"].append(f"number {x:g} is a value (in {n_cols_with[x]} cols)")
            elif cv.is_numeric and cv.num_min is not None and cv.num_min <= x <= cv.num_max:
                h(key)["num_in_range"] = 1
            if x.is_integer() and 1900 <= x <= 2100 and int(x) in cv.date_years:
                h(key)["year_in_dates"] = 1
                h(key)["_why"].append(f"year {int(x)} in dates")
    return hits


def column_profile(cv: ColumnValues | None) -> dict:
    """Static, question-independent facts about a column's contents."""
    import math
    if cv is None:
        return {"col_log_distinct": 0.0, "col_is_numeric": 0, "col_is_long_text": 0, "col_truncated": 0}
    return {"col_log_distinct": round(math.log1p(cv.n_distinct), 3),
            "col_is_numeric": int(cv.is_numeric),
            "col_is_long_text": int(cv.is_long_text),
            "col_truncated": int(cv.truncated)}
