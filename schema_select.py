"""
schema_select.py — turn a ranked list of columns into the schema the LLM will see.

The ranker gives an ORDER. The LLM needs a SCHEMA that can actually be queried:
    1. take the top-k columns
    2. their tables are the "chosen tables"
    3. fill: if the chosen tables aren't connected, add the tables on the shortest foreign-key
       path between them (bridge tables) and the key columns of every join used
    4. optionally add each chosen table's primary key (often used in COUNT(...) or joins)

All names are lower-cased (table, column) pairs, as in the labels.
"""
from __future__ import annotations

from collections import deque


def fk_graph(schema) -> dict:
    """
    Table-level foreign-key graph of one database:
        {table: {neighbour_table: [(t1, c1, t2, c2), ...]}}   (undirected, lower-cased)
    Several FK edges can connect the same pair of tables (different columns).
    """
    g: dict = {t.lower(): {} for t in schema.tables}
    for t1, c1, t2, c2 in schema.foreign_keys:
        a, b = t1.lower(), t2.lower()
        if a == b:
            continue                                  # self-reference (e.g. employee.manager_id)
        edge = (a, c1.lower(), b, c2.lower())
        g.setdefault(a, {}).setdefault(b, []).append(edge)
        g.setdefault(b, {}).setdefault(a, []).append(edge)
    return g


def primary_keys(schema) -> dict:
    """{table: [pk columns]} lower-cased."""
    out: dict = {}
    for c in schema.columns:
        if c.is_pk:
            out.setdefault(c.table.lower(), []).append(c.name.lower())
    return out


def _shortest_path(graph: dict, sources: set, target: str) -> list | None:
    """BFS from ANY table already in the schema to `target`. Returns the table path or None."""
    prev = {s: None for s in sources}
    queue = deque(sorted(sources))          # sorted: a set's order changes between runs (hash seed)
    while queue:
        t = queue.popleft()
        if t == target:
            path = [t]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            return path[::-1]
        for n in graph.get(t, {}):
            if n not in prev:
                prev[n] = t
                queue.append(n)
    return None


def select_schema(ranked: list[tuple[str, str]], graph: dict, pks: dict, k: int,
                  fill: bool = True, add_pk: bool = True) -> dict:
    """
    ranked : columns in model order, best first, as (table, column)
    Returns {"columns": set, "tables": set, "added_tables": [...], "added_keys": [...],
             "unconnected": [...]}  (added_* = what the fill step contributed, for printing)
    """
    top = ranked[:k]
    cols = set(top)
    tables_in_order = list(dict.fromkeys(t for t, _ in top))      # best-scoring table first
    out = {"columns": cols, "tables": set(), "added_tables": [], "added_keys": [], "unconnected": []}
    if not tables_in_order:
        return out

    connected = {tables_in_order[0]}
    if fill:
        for t in tables_in_order[1:]:
            if t in connected:
                continue
            path = _shortest_path(graph, connected, t)
            if path is None:                                         # no FK route: keep the table anyway
                out["unconnected"].append(t)
                connected.add(t)
                continue
            for a, b in zip(path, path[1:]):
                if b not in connected and b != t:
                    out["added_tables"].append(b)
                for t1, c1, t2, c2 in graph[a][b]:                    # key columns of this join
                    for key in ((t1, c1), (t2, c2)):
                        if key not in cols:
                            cols.add(key)
                            out["added_keys"].append(key)
                connected.add(b)
    else:
        connected.update(tables_in_order)

    if add_pk:
        for t in sorted(connected):
            for c in pks.get(t, []):
                if (t, c) not in cols:
                    cols.add((t, c))
                    out["added_keys"].append((t, c))
    out["tables"] = connected
    return out
