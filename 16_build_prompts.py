"""
STEP 16 — Level 2 begins: build the prompt an LLM sees for every dev question, under 5 schema conditions.

Level 1 gave every dev question a ranked list of columns. Level 2 asks whether that actually helps
an LLM write correct SQL. The LLM, the prompt wording and the settings stay fixed; ONLY the schema
part of the prompt changes:

    condition   schema in the prompt                                  why it is there
    full        every column of the database                          today's default: the baseline to beat
    ours        top-k by the level-1 model + FK fill + PKs            our operating point (k chosen on TRAIN)
    ours_plus   the same with k + 5                                   sensitivity: more columns, fewer misses
    bm25        top-k by BM25 + FK fill + PKs, at BM25's own k        about the same coverage, more columns:
                                                                      isolates "fewer columns" from "coverage"
    oracle      exactly the gold columns + FK fill + PKs              the ceiling: perfect schema selection

The schema is written as CREATE TABLE statements, each column with a short comment (BIRD's
description, value notes, 3 example values) so the LLM sees the same information whichever columns
are included.

Questions are split by DATABASE:
    promptdev   debit_card_specializing + superhero (193 questions): used to settle the prompt wording
    test        the other 9 databases (1,341 questions): run ONCE per condition, after the prompt is frozen

    16.1  what goes into each condition (size, coverage, prompt tokens)
    16.2  one question, two prompts side by side (ours vs full)
    16.3  prompt size distribution and the cost of a full run

Run:  python 16_build_prompts.py                 (needs 15_test_on_dev.py: test_scores_dev.parquet)
      python 16_build_prompts.py --prompt-version v1   (the first wording, kept for comparison)
      python 16_build_prompts.py --no-evidence   (no BIRD hints in the prompt; uses the _noev ranker)
      python 16_build_prompts.py --qid 874       (the walkthrough question)
Out:  outputs/data/prompts_<tag>.parquet, outputs/data/example_prompt_<tag>_<condition>.txt
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.panel import Panel

import config
from common import console, explain, header, load_schemas, parse_args, print_df, save_fig, seed_everything
from llm_client import est_tokens, get_provider
from schema_select import fk_graph, primary_keys, select_schema
from value_index import load_values

PROMPT_DEV_DBS = ["debit_card_specializing", "superhero"]
CONDITIONS = ["full", "ours", "ours_plus", "bm25", "oracle"]
SYSTEM = "You are an expert data analyst who writes correct SQLite queries."
INSTRUCTIONS = {
    "v1": ("Write one SQLite query that answers the question. Use only the tables and columns in the "
           "schema above. Return only the SQL query, with no explanation."),
    # v2: three output-format rules, from reading the v1 failures on the 2 prompt-development databases
    "v2": ("Write one SQLite query that answers the question.\n"
           "Rules:\n"
           "- Use only the tables and columns in the schema above. Use the external knowledge for formulas "
           "and conditions.\n"
           "- Return only the columns the question asks for, in the order it asks for them. Do not add extra "
           "columns such as IDs, counts or names that were not requested.\n"
           "- When the question asks for the single highest, lowest, first or last item, use ORDER BY with "
           "LIMIT 1.\n"
           "- Write text values exactly as they are stored; the example values show the capitalisation.\n"
           "Return only the SQL query, with no explanation."),
}


def _extra(p):
    p.add_argument("--qid", type=int, default=874, help="question to show in 16.2")
    p.add_argument("--prompt-version", default="v2", choices=["v1", "v2"])
    p.add_argument("--k-ours", type=int, default=None, help="override k for 'ours' (default: chosen on train)")
    p.add_argument("--k-bm25", type=int, default=None, help="override k for 'bm25' (default: chosen on train)")


args = parse_args("Build level-2 prompts", extra=_extra)
seed_everything()
TAG = args.tag                                     # dev or dev_noev
HINTS = not args.no_evidence
PROMPT_VERSION = args.prompt_version
INSTRUCTION = INSTRUCTIONS[PROMPT_VERSION]

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
scores_path = config.TABLE_DIR / f"test_scores_{TAG}.parquet"
results_path = config.TABLE_DIR / f"test_results_{TAG}.csv"
for p in (scores_path, results_path):
    if not p.exists():
        console.print(f"[red]Missing {p.name}. Run 15_test_on_dev.py{' --no-evidence' if args.no_evidence else ''} first.[/red]")
        raise SystemExit(1)
scores = pd.read_parquet(scores_path)
res15 = pd.read_csv(results_path)
fin = res15[res15.section == "final schema"].set_index("setting")
K_OURS = args.k_ours or int(fin.loc["model (TEST), k from train", "k"])
K_BM25 = args.k_bm25 or int(fin.loc["bm25, k from train", "k"])
K = {"ours": K_OURS, "ours_plus": K_OURS + 5, "bm25": K_BM25}

labels = pd.read_parquet(config.TABLE_DIR / "labels_dev.parquet").set_index("question_id")
schemas = load_schemas("dev")
values = load_values("dev", schemas, log=lambda m: console.print(f"[dim]{m}[/dim]"))
graphs = {db: fk_graph(s) for db, s in schemas.items()}
pks = {db: primary_keys(s) for db, s in schemas.items()}


# ---------------------------------------------------------------------------
# Writing a schema as text
# ---------------------------------------------------------------------------
def q(name: str) -> str:
    """Quote an identifier only when needed: `School Name`, `Free Meal Count (K-12)`."""
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) else f"`{name}`"


def short(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def fmt_value(v) -> str:
    if isinstance(v, (int, float)):
        return str(v)
    return "'" + short(str(v), 25).replace("'", "''") + "'"


def column_line(c, cv) -> tuple[str, str]:
    """(definition, comment) for one column."""
    notes = []
    exp = (c.expanded_name or "").strip()
    if exp and exp.lower() != c.name.lower():
        notes.append(exp)
    if c.description and c.description.strip().lower() not in (c.name.lower(), exp.lower()):
        notes.append(short(c.description, 80))
    if c.value_description:
        notes.append(short(c.value_description, 80))
    samples = [s for s in (cv.samples if cv else []) if s is not None and str(s).strip() != ""][:3]
    if samples:
        notes.append("examples: " + ", ".join(fmt_value(s) for s in samples))
    return f"  {q(c.name)} {(c.type or 'text').upper()}", "; ".join(notes)


def render_schema(schema, keep: set | None) -> str:
    """CREATE TABLE text for the kept (table, column) keys; keep=None → the whole database."""
    db_vals = values.get(schema.db_id, {})
    blocks = []
    for table in schema.tables:
        cols = [c for c in schema.columns_of(table) if keep is None or c.key in keep]
        if not cols:
            continue
        items = [column_line(c, db_vals.get(c.key)) for c in cols]
        pk = [c for c in schema.columns_of(table) if c.is_pk and (keep is None or c.key in keep)]
        if pk:
            items.append((f"  PRIMARY KEY ({', '.join(q(c.name) for c in pk)})", ""))
        kept = {c.key for c in cols}
        for t1, c1, t2, c2 in schema.foreign_keys:
            if t1.lower() == table.lower() and (t1.lower(), c1.lower()) in kept and \
                    (keep is None or (t2.lower(), c2.lower()) in keep):
                items.append((f"  FOREIGN KEY ({q(c1)}) REFERENCES {q(t2)}({q(c2)})", ""))
        body = [code + ("," if i < len(items) - 1 else "") + (f"  -- {note}" if note else "")
                for i, (code, note) in enumerate(items)]
        blocks.append(f"CREATE TABLE {q(table)} (\n" + "\n".join(body) + "\n);")
    return "\n\n".join(blocks)


def build_messages(schema_text: str, question: str, evidence: str) -> list[dict]:
    hint = f"External knowledge: {evidence.strip()}\n" if HINTS and evidence.strip() else ""
    user = f"Database schema:\n\n{schema_text}\n\n{hint}Question: {question.strip()}\n\n{INSTRUCTION}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# Build every (question, condition)
# ---------------------------------------------------------------------------
sc = scores.copy()
sc["key"] = list(zip(sc.table.str.lower(), sc.column.str.lower()))
ranked = {}
for col, nm in [("score_test", "model"), ("bm25_qe", "bm25")]:
    for qid, g in sc.sort_values(["question_id", col, "table", "column"],
                                 ascending=[True, False, True, True]).groupby("question_id", sort=False).key:
        ranked[(qid, nm)] = list(g)

rows = []
for qid, lab in labels.iterrows():
    db, schema = lab.db_id, schemas[lab.db_id]
    gold = {tuple(c.split(".", 1)) for c in lab.gold_columns}
    sel = {"full": None}
    sel["ours"] = select_schema(ranked[(qid, "model")], graphs[db], pks[db], K["ours"])["columns"]
    sel["ours_plus"] = select_schema(ranked[(qid, "model")], graphs[db], pks[db], K["ours_plus"])["columns"]
    sel["bm25"] = select_schema(ranked[(qid, "bm25")], graphs[db], pks[db], K["bm25"])["columns"]
    sel["oracle"] = select_schema(sorted(gold), graphs[db], pks[db], len(gold))["columns"]
    for cond in CONDITIONS:
        keep = sel[cond]
        text = render_schema(schema, keep)
        msgs = build_messages(text, lab.question, lab.evidence)
        kept = {c.key for c in schema.columns} if keep is None else keep
        rows.append({"question_id": qid, "db_id": db,
                     "split_set": "promptdev" if db in PROMPT_DEV_DBS else "test",
                     "condition": cond, "k": K.get(cond, -1), "n_columns": len(kept),
                     "n_tables": len({t for t, _ in kept}), "covers_all_gold": gold <= kept,
                     "prompt_tokens_est": sum(est_tokens(m["content"]) for m in msgs),
                     "system": msgs[0]["content"], "user": msgs[1]["content"],
                     "gold_sql": lab.SQL, "difficulty": lab.difficulty, "prompt_version": PROMPT_VERSION,
                     "hints": HINTS})
P = pd.DataFrame(rows)

# ---------------------------------------------------------------------------
header(f"16.1  The 5 conditions ({'with' if HINTS else 'without'} hints, prompt {PROMPT_VERSION})",
       f"k chosen on train: ours = {K['ours']}, ours_plus = {K['ours_plus']}, bm25 = {K['bm25']}")
summ = (P.groupby(["split_set", "condition"], sort=False)
        .agg(questions=("question_id", "nunique"), avg_columns=("n_columns", "mean"),
             avg_tables=("n_tables", "mean"), covers_all_gold=("covers_all_gold", "mean"),
             avg_prompt_tokens=("prompt_tokens_est", "mean"))
        .reset_index())
summ["condition"] = pd.Categorical(summ.condition, CONDITIONS)
summ = summ.sort_values(["split_set", "condition"], ascending=[False, True])
print_df(summ.round({"avg_columns": 1, "avg_tables": 1, "covers_all_gold": 3, "avg_prompt_tokens": 0}),
         "per question, averaged (test = the 9 reported databases)")
explain("covers_all_gold = share of questions whose prompt schema holds every column the gold SQL uses.\n"
        "Below 100%, the LLM cannot be right unless it guesses a column it was not shown. 'ours' and\n"
        "'bm25' sit at about the same coverage with very different sizes: comparing their accuracy\n"
        "tells whether FEWER columns help, separately from coverage.")

# ---------------------------------------------------------------------------
qid = args.qid if args.qid in labels.index else int(labels.index[0])
lab = labels.loc[qid]
header(f"16.2  One question, two prompts: question {qid} ({lab.db_id})")
console.print(Panel(f"[bold yellow]Q:[/bold yellow] {lab.question}\n[bold cyan]hint:[/bold cyan] {lab.evidence}\n"
                    f"[dim]gold SQL: {lab.SQL}[/dim]", expand=False))
for cond in ("ours", "full"):
    r = P[(P.question_id == qid) & (P.condition == cond)].iloc[0]
    txt = r.user
    shown = txt if len(txt) < 3500 else txt[:2200] + f"\n\n[... {len(txt) - 2200:,} more characters ...]"
    console.print(Panel(shown, title=f"{cond}: {r.n_columns} columns, ~{r.prompt_tokens_est:,} tokens, "
                                     f"covers gold: {r.covers_all_gold}", expand=False))
for cond in CONDITIONS:
    r = P[(P.question_id == qid) & (P.condition == cond)].iloc[0]
    (config.TABLE_DIR / f"example_prompt_{TAG}_{cond}.txt").write_text(f"[system]\n{r.system}\n\n[user]\n{r.user}\n")
explain("Same question, same instructions, same hint; only the schema block differs. The full\n"
        f"prompts for all 5 conditions are saved as outputs/data/example_prompt_{TAG}_<condition>.txt.")

# ---------------------------------------------------------------------------
header("16.3  Prompt sizes and what a full run costs")
fig, ax = plt.subplots(figsize=(9, 4))
test = P[P.split_set == "test"]
colors = {"full": "#B3B3B3", "ours": "#1D9E75", "ours_plus": "#5DCAA5", "bm25": "#534AB7", "oracle": "#D85A30"}
bins = np.logspace(np.log10(max(50, test.prompt_tokens_est.min())), np.log10(test.prompt_tokens_est.max()), 40)
for cond in CONDITIONS:
    ax.hist(test[test.condition == cond].prompt_tokens_est, bins=bins, histtype="step", lw=2,
            color=colors[cond], label=f"{cond} (median {test[test.condition == cond].prompt_tokens_est.median():,.0f})")
ax.set_xscale("log")
ax.set_xlabel("prompt tokens (log scale)")
ax.set_ylabel("questions")
ax.set_title("Prompt size per question, test set")
ax.legend(fontsize=8)
save_fig(fig, f"16_prompt_sizes_{TAG}")

try:
    prov = get_provider("azure")
    p_in, p_out, label = prov.price_in, prov.price_out, prov.model
except SystemExit:
    p_in, p_out, label = 0.40, 1.60, "gpt-4.1-mini (assumed prices)"
OUT_TOK = 80                                        # a typical SQL answer
plan = []
for name, df_, reps in [("A  prompt development (2 conditions × ~4 versions)", P[(P.split_set == "promptdev") &
                                                                                   P.condition.isin(["full", "ours"])], 4),
                        ("B  main test (5 conditions × 1)", test, 1),
                        ("C  noise check (200 q × 2 conditions × 2 repeats)",
                         test[test.condition.isin(["full", "ours"])].sample(frac=200 / test.question_id.nunique(),
                                                                            random_state=config.SEED), 2)]:
    calls = len(df_) * reps
    tin = df_.prompt_tokens_est.sum() * reps
    plan.append({"part": name, "calls": calls, "input tokens (M)": round(tin / 1e6, 2),
                 "est. cost (USD)": round(tin / 1e6 * p_in + calls * OUT_TOK / 1e6 * p_out, 2)})
plan = pd.DataFrame(plan)
plan.loc[len(plan)] = {"part": "total", "calls": plan.calls.sum(), "input tokens (M)": plan["input tokens (M)"].sum(),
                       "est. cost (USD)": plan["est. cost (USD)"].sum()}
print_df(plan, f"cost estimate for {label} at ${p_in}/M in, ${p_out}/M out, ~{OUT_TOK} output tokens per call")

out = config.TABLE_DIR / f"prompts_{TAG}.parquet"
P.to_parquet(out, index=False)
console.print(f"\n[bold green]✅ saved {len(P):,} prompts ({P.question_id.nunique():,} questions × {len(CONDITIONS)} "
              f"conditions) → {out.relative_to(config.ROOT)}[/bold green]")
