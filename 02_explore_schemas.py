"""
STEP 2 — Explore the databases (the "haystack" we search in).

For every question, the ranker scores EVERY column of that question's database.
So the size and shape of each schema = how hard the search is.

Run:  python 02_explore_schemas.py
      python 02_explore_schemas.py --db california_schools     (pick which DB to print in detail)
"""
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from common import (console, explain, header, load_questions, load_schemas, parse_args,
                    print_df, print_schema, sample_rows, save_fig)

args = parse_args("Explore BIRD database schemas",
                  extra=lambda p: p.add_argument("--db", default=None, help="database to inspect"))
schemas = load_schemas(args.split)
questions = load_questions(args.split)

# ---------------------------------------------------------------------------
header("2.1  Every database at a glance")
rows = []
for db_id, s in schemas.items():
    n_cols = len(s.columns)
    rows.append({
        "db_id": db_id,
        "n_tables": len(s.tables),
        "n_columns": n_cols,
        "foreign_keys": len(s.foreign_keys),
        "cols/table": round(n_cols / max(len(s.tables), 1), 1),
        "% cols described": f"{sum(bool(c.description) for c in s.columns) / max(n_cols, 1):.0%}",
        "questions": int((questions.db_id == db_id).sum()),
    })
overview = pd.DataFrame(rows).sort_values("n_columns", ascending=False)
print_df(overview, "databases sorted by number of columns", max_rows=30)
console.print(f"total columns across all databases: [bold]{overview.n_columns.sum():,}[/bold]")

fig, ax = plt.subplots(figsize=(10, 4))
ax.barh(overview.db_id[::-1], overview.n_columns[::-1], color="#534AB7", label="columns")
ax.barh(overview.db_id[::-1], overview.n_tables[::-1], color="#1D9E75", label="tables")
ax.set_xlabel("count")
ax.set_title("Haystack size per database: tables and columns")
ax.legend()
save_fig(fig, f"02_schema_sizes_{args.split}")
explain("'n_columns' is the number of candidates the ranker must score for each question\n"
        "on that database. Bigger haystack → harder to find the few needed columns.")

# ---------------------------------------------------------------------------
db_id = args.db or overview.db_id.iloc[len(overview) // 2]       # a medium-sized DB by default
schema = schemas[db_id]
header(f"2.2  Full schema of '{db_id}'",
       "PK = primary key, FK→ = foreign key (how tables join). Descriptions come from BIRD's CSVs.")
print_schema(schema)

# ---------------------------------------------------------------------------
header(f"2.3  Real rows from '{db_id}'", "Values matter: '2019' in a question can point to a column.")
for table in schema.tables[:4]:
    rows = sample_rows(schema, table, n=3)
    if not rows.empty:
        print_df(rows.iloc[:, :8], f"{table} (first 3 rows, first 8 columns)", max_width=25)
explain("The ranker can't see the question's answer, but it CAN look at column values.\n"
        "If the question says 'Alameda' and a column contains 'Alameda', that column is likely needed.")

# ---------------------------------------------------------------------------
header(f"2.4  How the tables of '{db_id}' connect (foreign-key graph)")
G = nx.Graph()
G.add_nodes_from(schema.tables)
for t1, c1, t2, c2 in schema.foreign_keys:
    G.add_edge(t1, t2, label=f"{c1}→{c2}")
fk_df = pd.DataFrame(schema.foreign_keys, columns=["table", "column", "→ table", "→ column"])
print_df(fk_df, "foreign keys")

fig, ax = plt.subplots(figsize=(8, 6))
pos = nx.spring_layout(G, seed=3)
sizes = [300 + 60 * len(schema.columns_of(t)) for t in G.nodes]
nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color="#CECBF6", edgecolors="#534AB7", ax=ax)
nx.draw_networkx_labels(G, pos, font_size=9, ax=ax)
nx.draw_networkx_edges(G, pos, edge_color="#888", ax=ax)
nx.draw_networkx_edge_labels(G, pos, nx.get_edge_attributes(G, "label"), font_size=7, ax=ax)
ax.set_title(f"{db_id}: tables (size = #columns) joined by foreign keys")
ax.axis("off")
save_fig(fig, f"02_fk_graph_{db_id}")
explain("If the ranker picks two tables that aren't directly connected, we must also add\n"
        "the tables on the path between them, or the SQL can't join them. This graph is how we'll do it.")

# ---------------------------------------------------------------------------
header("2.5  Column types across all databases")
all_cols = pd.concat([s.to_frame() for s in schemas.values()])
type_counts = all_cols.type.value_counts().rename_axis("type").reset_index(name="count")
print_df(type_counts, "column types")
console.print(f"primary keys: {all_cols.is_pk.mean():.1%} of columns,  "
              f"foreign keys: {all_cols.is_fk.mean():.1%} of columns")
