"""
STEP 17 — Ask the LLM for SQL: every (question, condition) prompt from step 16 → one SQL query.

The same model, the same settings (gpt-4.1-mini: temperature 0, at most 400 output tokens; reasoning
models such as gpt-6-luna: reasoning effort low) for every condition, so
the only thing that changes between conditions is the schema in the prompt.

Which questions (--set):
    promptdev   the 2 prompt-development databases (193 questions): try prompt wordings here
    test        the 9 reported databases (1,341 questions): run once the prompt is frozen
    noise       200 test questions × (full, ours) × 2 extra repeats: how much answers move between
                identical calls (temperature 0 is not perfectly deterministic on hosted APIs)

Before calling anything it prints the plan: calls, how many are already cached, tokens, cost, time.
Every answer is cached (llm_client.py), so re-running the command resumes where it stopped.

Run:  python 17_generate_sql.py --provider gold --set test          (free dry run of the whole pipeline)
      python 17_generate_sql.py --provider azure --set promptdev    (~1,000 calls, cents)
      python 17_generate_sql.py --provider azure --set test         (6,705 calls, ~$4, ~1 hour)
      python 17_generate_sql.py --provider azure --set test --limit 20   (smoke test: 20 questions)
      python 17_generate_sql.py --provider ollama --set test --conditions full,ours,oracle
Out:  outputs/data/generations_<model tag>_<tag>_<set>.parquet
"""
import time

import pandas as pd
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

import config
from common import console, explain, header, parse_args, print_df, print_sql, seed_everything
from llm_client import cached, describe_params, get_provider, run_requests

CONDITIONS = ["full", "ours", "ours_plus", "bm25", "oracle"]
NOISE_Q, NOISE_CONDITIONS, NOISE_REPEATS = 200, ["full", "ours"], [1, 2]


def _extra(p):
    p.add_argument("--provider", default="gold", help="azure | ollama | openai_compat | gold | gold-if-covered")
    p.add_argument("--model", default=None, help="override the model name (e.g. qwen2.5-coder:14b)")
    p.add_argument("--set", dest="qset", default="promptdev", choices=["promptdev", "test", "noise"])
    p.add_argument("--conditions", default=",".join(CONDITIONS))
    p.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    p.add_argument("--yes", action="store_true", help="don't ask before spending money")


args = parse_args("Generate SQL with an LLM", extra=_extra)
seed_everything()
TAG = args.tag
prov = get_provider(args.provider, args.model)
conds = [c.strip() for c in args.conditions.split(",") if c.strip()]

P = pd.read_parquet(config.TABLE_DIR / f"prompts_{TAG}.parquet")
if args.qset == "noise":
    test_q = sorted(P[P.split_set == "test"].question_id.unique())
    pick = pd.Series(test_q).sample(n=min(NOISE_Q, len(test_q)), random_state=config.SEED)
    P = P[P.question_id.isin(pick) & P.condition.isin(NOISE_CONDITIONS)]
    repeats = NOISE_REPEATS
else:
    P = P[(P.split_set == args.qset) & P.condition.isin(conds)]
    repeats = [0]
if args.limit:
    keep = sorted(P.question_id.unique())[: args.limit]
    P = P[P.question_id.isin(keep)]

requests = []
for r in P.itertuples():
    for rep in repeats:
        requests.append({"question_id": r.question_id, "db_id": r.db_id, "condition": r.condition, "repeat": rep,
                         "messages": [{"role": "system", "content": r.system}, {"role": "user", "content": r.user}],
                         "gold_sql": r.gold_sql, "covers_all_gold": r.covers_all_gold})

# ---------------------------------------------------------------------------
header(f"17.1  The plan: {prov.tag}, set = {args.qset}",
       f"{describe_params(prov)}, "
       f"prompt {P.prompt_version.iloc[0] if len(P) else '?'}, {'with' if P.hints.iloc[0] else 'without'} hints")
done = sum(cached(prov, q["messages"], q["repeat"]) is not None for q in requests) if not prov.is_test else 0
todo_tok = P.prompt_tokens_est.sum() * len(repeats) * (len(requests) - done) / max(1, len(requests))
OUT_TOK = prov.out_tokens_est
cost = todo_tok / 1e6 * prov.price_in + (len(requests) - done) * OUT_TOK / 1e6 * prov.price_out
minutes = max((len(requests) - done) / (0.9 * prov.rpm) if prov.rpm else 0,
              (todo_tok + (len(requests) - done) * OUT_TOK) / (0.9 * prov.tpm) if prov.tpm else 0)
by_cond = P.groupby("condition").agg(questions=("question_id", "nunique"), avg_prompt_tokens=("prompt_tokens_est", "mean"))
by_cond["calls"] = by_cond.questions * len(repeats)
print_df(by_cond.reindex([c for c in CONDITIONS if c in by_cond.index]).round(0).reset_index(), "calls per condition")
print_df(pd.DataFrame([{"calls": len(requests), "already cached": done, "to call now": len(requests) - done,
                        "input tokens to send (M)": round(todo_tok / 1e6, 2),
                        "est. cost (USD)": round(cost, 2) if not prov.is_test else 0,
                        "est. time (min, rate limits)": round(minutes, 0) if prov.rpm or prov.tpm else "?"}]),
         "this run")
if prov.is_test:
    explain(f"'{prov.name}' is a TEST provider: no LLM is called. It checks the pipeline: "
            + ("scoring must give 100% execution accuracy." if prov.name == "gold" else
               "execution accuracy must equal schema coverage for every condition."))
elif len(requests) - done > 50 and not args.yes:
    if input(f"Send {len(requests) - done:,} requests (≈ ${cost:.2f})? [y/N] ").strip().lower() != "y":
        console.print("[yellow]Stopped. Nothing was sent.[/yellow]")
        raise SystemExit(0)

# ---------------------------------------------------------------------------
header("17.2  Generating")
t0 = time.time()
stats = {"tokens_in": 0, "tokens_out": 0, "errors": 0}
with Progress(TextColumn("[bold]{task.description}"), BarColumn(), MofNCompleteColumn(),
              TextColumn("{task.fields[info]}"), TimeRemainingColumn(), console=console) as bar:
    task = bar.add_task("SQL", total=len(requests), info="")

    def on_done(rec):
        stats["tokens_in"] += rec["prompt_tokens"]
        stats["tokens_out"] += rec["completion_tokens"]
        stats["errors"] += bool(rec["error"])
        bar.update(task, advance=1, info=f"in {stats['tokens_in'] / 1e6:.2f}M · out {stats['tokens_out'] / 1e3:.0f}k "
                                         f"· errors {stats['errors']}")

    out = run_requests(requests, prov, on_done=on_done)
G = pd.DataFrame(out).sort_values(["question_id", "condition", "repeat"]).reset_index(drop=True)
G["model"] = prov.tag
console.print(f"done in {(time.time() - t0) / 60:.1f} min")

# ---------------------------------------------------------------------------
header("17.3  What came back")
summary = G.groupby("condition").agg(
    calls=("sql", "size"), errors=("error", lambda s: (s != "").sum()), empty_sql=("sql", lambda s: (s == "").sum()),
    from_cache=("cached", "sum"), avg_prompt_tokens=("prompt_tokens", "mean"),
    avg_output_tokens=("completion_tokens", "mean"), avg_latency_s=("latency_s", "mean"))
print_df(summary.reindex([c for c in CONDITIONS if c in summary.index]).round(2).reset_index(), "per condition")
real_in, real_out = G.prompt_tokens.sum(), G.completion_tokens.sum()
if real_in:
    console.print(f"actual tokens this set: {real_in:,} in, {real_out:,} out  →  "
                  f"${real_in / 1e6 * prov.price_in + real_out / 1e6 * prov.price_out:.2f} at the assumed prices")
if (G.error != "").any():
    print_df(G[G.error != ""][["question_id", "condition", "error"]].head(10), "first errors (re-run to retry them)")
ex = G[G.sql != ""].iloc[0]
print_sql(ex.sql, title=f"example: question {ex.question_id}, condition {ex.condition}")
out_path = config.TABLE_DIR / f"generations_{prov.tag}_{TAG}_{args.qset}.parquet"
if args.limit:
    out_path = out_path.with_name(out_path.stem + f"_limit{args.limit}.parquet")
G.to_parquet(out_path, index=False)
console.print(f"\n[bold green]✅ saved {len(G):,} generations → {out_path.relative_to(config.ROOT)}[/bold green]\n"
              f"next: python 18_execute_and_score.py --provider {args.provider}"
              f"{' --model ' + args.model if args.model else ''} --set {args.qset}"
              f"{' --limit ' + str(args.limit) if args.limit else ''}{' --no-evidence' if args.no_evidence else ''}")
