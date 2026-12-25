"""
prompt_builder.py — the level-2 prompt, as a reusable module.

The same text step 16 writes for BIRD dev (copied from it unchanged, and checked byte for byte
against prompts_dev.parquet by step 24), so prompts for other datasets are written identically:
a system line, the schema as CREATE TABLE statements with a comment per column (description,
value notes, 3 example values), optional external knowledge, the question, and the v2 rules.
"""
import re

SYSTEM = "You are an expert data analyst who writes correct SQLite queries."
INSTRUCTIONS = {
    "v1": ("Write one SQLite query that answers the question. Use only the tables and columns in the "
           "schema above. Return only the SQL query, with no explanation."),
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


def render_schema(schema, keep: set | None, values: dict) -> str:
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


def build_messages(schema_text: str, question: str, evidence: str, hints: bool = True,
                   version: str = "v2") -> list[dict]:
    hint = f"External knowledge: {evidence.strip()}\n" if hints and evidence.strip() else ""
    user = f"Database schema:\n\n{schema_text}\n\n{hint}Question: {question.strip()}\n\n{INSTRUCTIONS[version]}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
