"""
text_features.py — turning schemas and questions into words, and scoring them with BM25.

Used by 06_features_bm25.py (and later feature scripts). Three pieces:

  1. tokenize()          text  → list of normalised words   (with a stage-by-stage view)
  2. column_document()   one schema column → the text we search ("its document")
  3. BM25                score every column document of a database against a query
"""
from __future__ import annotations

import math
import re
from collections import Counter

import pandas as pd

# ---------------------------------------------------------------------------
# 1. Tokenizer
# ---------------------------------------------------------------------------
# Common English words that carry no meaning for matching, plus BIRD's evidence phrasing
# ("X refers to Y", "X represents Y"). Deliberately small: words like "id", "mean",
# "average", "top" stay, because they DO hint at columns.
STOP_WORDS = set("""
a an the of in on at to for from by with as and or not no
is are was were be been being am do does did has have had
what which who whom whose where when why how many much
this that these those it its they them their there here
please give list show find tell me us
refer refers referred represent represents mean means stand stands
contain contains data
""".split())
# ↑ last line: BIRD evidence boilerplate ("A3 contains the data of region"). Tune this list
#   on BIRD *train* only, never by peeking at dev results.


def split_identifier(text: str) -> str:
    """Split code-style names into words: GradeLevel → Grade Level, CDSCode → CDS Code."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)          # camelCase
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)       # ACRONYMWord
    return text.replace("_", " ")


def light_stem(word: str) -> str:
    """Very light plural stripping: cities → city, students → student, class stays class."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize_stages(text: str) -> list[tuple[str, object]]:
    """Same as tokenize(), but returns every intermediate stage (for printing)."""
    s1 = split_identifier(text)
    s2 = s1.lower()
    s3 = re.findall(r"[a-z0-9]+", s2)
    s4 = [w for w in s3 if w not in STOP_WORDS]
    s5 = [light_stem(w) for w in s4]
    return [("0. raw", text),
            ("1. split camelCase / snake_case", s1),
            ("2. lowercase", s2),
            ("3. keep letters + digits", s3),
            ("4. drop stop words", s4),
            ("5. stem plurals", s5)]


def tokenize(text: str) -> list[str]:
    return tokenize_stages(text)[-1][1]


# ---------------------------------------------------------------------------
# 2. Column documents
# ---------------------------------------------------------------------------
def column_document(col, name_only: bool = False) -> str:
    """
    The text that represents one column.

      full      : table + column + expanded name + description + value description
      name_only : table + column + expanded name   (no free-text descriptions)

    Two versions let the model learn whether a match came from the NAME (strong) or from
    a long description (weaker, more accidental).
    """
    parts = [col.table, col.name, col.expanded_name]
    if not name_only:
        parts += [col.description, col.value_description]
    # drop exact duplicates (BIRD often repeats the expanded name as the description)
    seen, out = set(), []
    for p in parts:
        if p and p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    return " ".join(out)


# ---------------------------------------------------------------------------
# 3. BM25
# ---------------------------------------------------------------------------
class BM25:
    """
    Okapi BM25 over one database's column documents.

        score(Q, D) = Σ_{w in Q}  IDF(w) · f(w,D)·(k1+1) / ( f(w,D) + k1·(1 − b + b·|D|/avgdl) )
        IDF(w)      = ln(1 + (N − n(w) + 0.5) / (n(w) + 0.5))

    docs: {key: list_of_tokens}, where key identifies a column, e.g. ("district", "a3").
    """

    def __init__(self, docs: dict, k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.doc_len = {k: len(v) for k, v in docs.items()}
        self.avgdl = sum(self.doc_len.values()) / max(self.N, 1)
        self.tf = {k: Counter(v) for k, v in docs.items()}
        self.df = Counter(w for v in docs.values() for w in set(v))   # in how many docs is w?

    def idf(self, w: str) -> float:
        n = self.df.get(w, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def _term(self, w: str, key) -> float:
        f = self.tf[key][w]
        if f == 0:
            return 0.0
        norm = self.k1 * (1 - self.b + self.b * self.doc_len[key] / self.avgdl)
        return self.idf(w) * f * (self.k1 + 1) / (f + norm)

    def score(self, query_tokens: list[str]) -> dict:
        """BM25 score of every document for this query (each query word counted once)."""
        q = list(dict.fromkeys(query_tokens))
        return {key: sum(self._term(w, key) for w in q) for key in self.docs}

    def explain(self, query_tokens: list[str], key) -> pd.DataFrame:
        """Word-by-word breakdown of one document's score: what matched and how much it added."""
        rows = []
        for w in dict.fromkeys(query_tokens):
            f = self.tf[key][w]
            if f:
                rows.append({"word": w, "times in doc": f, f"docs containing it (of {self.N})": self.df[w],
                             "IDF": round(self.idf(w), 2), "contribution": round(self._term(w, key), 2)})
        return pd.DataFrame(rows)
