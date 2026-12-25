# Schema ranker: level 1 of the text-to-SQL project

**Goal:** given a question and a database, rank every column by how likely the
correct SQL needs it, so the LLM only sees the few relevant tables/columns.

This folder sets up the training (data, graded labels, candidate table, leakage-free
folds) and builds features. No model is trained yet.

## Setup (once)

```bash
cd "untitled folder 2"            # this folder
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash 00_download_bird.sh          # BIRD dev set → data/bird/
```

If the download link fails, get the dev set from https://bird-bench.github.io
and unzip it anywhere inside `data/bird/` (also unzip `dev_databases.zip` inside it).

## Run the steps in order

| Step | Command | What you'll see |
|---|---|---|
| 1 | `python 01_explore_questions.py` | Real questions, evidence hints and gold SQL; how complex the SQL is |
| 2 | `python 02_explore_schemas.py` | Every database's size, one full schema with descriptions, real rows, the foreign-key graph |
| 3 | `python 03_extract_labels.py --show 8` | Gold SQL → which tables/columns it uses (the **labels**) and each column's **role** (filter / display / sort / group / join / COUNT), with a resolution trace for each example |
| 4 | `python 04_build_candidates.py` | One row per (question, column), grouped by question; the random-ranking baseline |
| 5 | `python 05_make_splits.py` | Why random splits leak; database-grouped folds; the exact (X, y, group) arrays LightGBM will get |
| 6 | `python 06_features_bm25.py --qid 89` | Tokenizer stage by stage, column documents, a BM25 walkthrough with per-word scores, BM25 as a ranker vs random, what BM25 can't see |
| 7 | `python 07_features_values.py --qid 895` | What values each column holds, question phrases/quotes/numbers, which columns light up and why, feature lift, BM25 blind spot coverage, noisy matches |
| 8 | `python 08_features_table.py --qid 89` | Why join keys are invisible to steps 6–7, tables ranked by their best column, key partners and "both ends relevant", finding join keys and gold tables, correlation of all 42 features |
| 8b | `python 08b_features_answer.py --qid 874` | What the question asks for (who / when / how many / highest / average), which columns are name-, date- or number-like, and the combined answer-type features; how much more often they fire on gold display/sort/count columns |
| 9 | `python 09_train_ranker.py --qid 89` | Trains LightGBM LambdaRank (and a pointwise classifier) with 5-fold CV by database + inner early stopping; per-fold table, learning curves, BM25 vs model ranking for one question, feature importance |
| 10 | `python 10_evaluate.py` | Model vs baselines: coverage curves, k needed for 80/90/95% coverage, paired bootstrap CIs (by question and by database), McNemar test, per-database results, fixed/broken questions, table coverage |
| 11 | `python 11_ablations.py` | Retrains without each feature group and without evidence (builds `_noev` features automatically); Δ vs full model with bootstrap CIs; how much the hint matters per database (~2–3 min) |
| 12 | `python 12_seed_stability.py` | Retrains with 5 seeds: noise level (±) of every metric, and whether a seed ensemble helps (~2 min) |
| 13 | `python 13_schema_fill.py --qid 89` | Ranked columns → final schema (top-k + foreign-key path fill + primary keys); final coverage vs schema size; chooses k; coverage by column role and per database (micro vs macro); saves the schema per question |
| 14 | `python 14_error_analysis.py` | Every gold column the final schema misses, with an automatic cause; per-database breakdown; exports a CSV for hand-labelling |
| 15 | `python 15_test_on_dev.py` | **The honest test** (needs the BIRD train bundle): trains on all train databases, picks trees and k on train only, scores dev once; ranking vs BM25 with CIs, final schema coverage, per role and database, learning curve vs number of training databases (~15 min; `--skip-curve` for ~2 min) |

- Plots are saved to `outputs/figures/`. Add `SHOW=1` in front of a command to also pop them up.
- Tables are saved to `outputs/data/` (`labels_dev.parquet`, `candidates_dev.parquet`, `folds_dev.parquet`).
- Every script takes `--split dev` (default) or `--split train`.
- `--no-evidence` (steps 06–10, including 08b) pretends BIRD's evidence hints don't exist, as with real users;
  outputs get a `_noev` suffix, e.g. `python 09_train_ranker.py --no-evidence`.
- `python 02_explore_schemas.py --db california_schools` prints a specific database.
- `python show_question.py --qid 89` shows every row (all columns) of one question and saves
  `outputs/data/question_89_dev.csv`.

## Level 2: does the smaller schema help an LLM write correct SQL?

A frozen LLM writes SQL for every dev question under 5 schema conditions (full, ours, ours + 5 columns,
BM25 at equal coverage, oracle). Execution accuracy is compared with paired tests. Questions from 2 dev
databases are kept for prompt development; the other 9 are the test set.

| Step | Command | What it does |
|---|---|---|
| 16 | `python 16_build_prompts.py` | Writes every prompt (5 conditions × 1,534 questions), shows two side by side, estimates tokens and cost |
| 17 | `python 17_generate_sql.py --provider azure --set promptdev` | Calls the LLM (cached, rate-limited, resumable). Sets: `promptdev`, `test`, `noise`. `--limit 20` for a smoke test |
| 18 | `python 18_execute_and_score.py --provider azure --set promptdev` | Runs predicted and gold SQL on SQLite, BIRD-style set comparison, failure categories |
| 19 | `python 19_analysis.py --provider azure` | EX with CIs by database, McNemar pairs, coverage split, difficulty, database, failures, cost, noise |

Setup: `pip install -r requirements.txt`, and a `.env` in the project folder (never committed):
```
AZURE_OPENAI_BASE_URL=https://<resource>.services.ai.azure.com/openai/v1/
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_DEPLOYMENT=gpt-4.1-mini
```
Free pipeline checks first: `--provider gold` must give 100% EX; `--provider gold-if-covered` must give
EX = schema coverage. Other providers: `ollama` (local, e.g. `--model qwen2.5-coder:7b`), `openai_compat`.

## Level 1 extension: embedding features (no LLM calls)

Does meaning-based matching (a sentence-embedding model) add anything to BM25 and value hits?
The decision rule is fixed in advance and printed first by step 21: the final schema at k = 15 must
cover at least +1.0 point more train questions (out-of-fold), with the 95% interval by database
above 0. Dev is scored once afterwards as a check.

Install once: `pip install sentence-transformers` (downloads BAAI/bge-small-en-v1.5, ~130 MB, on the first run).

| Step | Command | What it does |
|---|---|---|
| 20 | `python 20_embed_features.py --split train` then `python 20_embed_features.py` | Embeds every column (readable names, descriptions, 3 example values) and every question; 12 features (cosines, ranks, z-scores, table-level); embeddings alone vs BM25; which BM25-blind columns they find. Saves `emb_feat_<tag>.parquet`, not `feat_*`, so steps 09–15 stay unchanged |
| 21 | `python 21_embed_compare.py` | Baseline (58 features) vs + embeddings, same folds and settings; primary test with the verdict; ranking metrics; coverage vs size; feature use; per database; dev once (~15–20 min) |

## Second model and model comparison (step 26)

The same level-2 prompts with another model, then every model side by side on the same questions.
`llm_client.py` handles reasoning models (GPT-5.x / 6.x, o-series: no temperature, `reasoning_effort`,
detected from the deployment name) and self-hosted Foundry managed-compute models (billed per GPU-hour;
`AZURE_OPENAI_WORKERS` sets parallel requests). Answers are cached, so re-running never pays twice.

Qwen3-Coder-30B-A3B-Instruct-FP8 on Foundry managed compute (1 × H100), all 11 dev databases:
```
export AZURE_OPENAI_WORKERS=48 AZURE_OPENAI_RPM=10000 AZURE_OPENAI_TPM=50000000
M=qwen--qwen3-coder-30b-a3b-instruct-fp8
python 17_generate_sql.py --provider azure --model $M --set promptdev --yes && python 17_generate_sql.py --provider azure --model $M --set test --yes
# delete the deployment now (it bills per hour); scoring is local:
python 18_execute_and_score.py --provider azure --model $M --set promptdev && python 18_execute_and_score.py --provider azure --model $M --set test && python 19_analysis.py --provider azure --model $M
```

| Step | Command | What it does |
|---|---|---|
| 26 | `python 26_compare_models.py` | Every model × schema on the same questions: accuracy, tokens, real cost; model vs model paired (bootstrap CI, McNemar); accuracy–cost figure |

## Future work: routing

Not part of the project for now. Idea: before calling the LLM, predict whether the pruned schema
misses a gold column and send those questions with the full schema instead.

## BIRD train (the honest test)

BIRD train is ~40 GB of SQLite, too big for a laptop. The pipeline only needs each column's
values (step 07's cache) plus small JSON/CSV files, so a Colab notebook builds a small bundle:

1. Open `colab/colab_export_train.ipynb` in Google Colab (File → Upload notebook), CPU runtime.
2. Run all cells. When asked, upload `colab/colab_code.zip` (if you change `common.py`,
   `value_index.py` or `text_features.py`, rebuild it: `cd colab && zip -j colab_code.zip ../config.py ../common.py ../text_features.py ../value_index.py ../export_train_bundle.py`).
3. Download `bird_train_bundle.tar.gz` from Drive → `text-to-sql-train`, then
   `tar xzf ~/Downloads/bird_train_bundle.tar.gz -C ~/Desktop/text-to-sql`
4. Run the steps on train, then the test:
   ```bash
   for s in 03_extract_labels 04_build_candidates 05_make_splits 06_features_bm25 07_features_values 08_features_table 08b_features_answer 09_train_ranker; do python $s.py --split train || break; done && python 15_test_on_dev.py
   ```
   Run the steps with `--split train`. Don't use `07 --rebuild-values` on train (no SQLite files locally).

On the IISc cluster instead: `python export_train_bundle.py --out ~/bird_bundle`.

## Files

```
config.py               paths and settings
common.py               loaders (questions, schemas, descriptions), pretty printing, metrics
                        (evaluate_ranking: FullCov@k / Recall@k for any score column)
text_features.py        tokenizer, column documents, BM25 (with per-word explain)
value_index.py          distinct values per column (cached), phrase/quote/number matching
ranker.py               the cross-validated LightGBM training loop (shared by steps 09, 11, 12)
schema_select.py        FK graph, shortest join paths, select_schema(): ranked columns → final schema
00_download_bird.sh     download + unzip BIRD
01–05_*.py              one script per section, run in order
```

## What comes next

1. Hand-label ~50 rows of `outputs/data/errors_dev.csv` (column `manual_label`) to decide the next feature
2. Download BIRD **train** (`bash 00_download_bird.sh train`, or build it on Colab/cluster); tune with CV
   on train, train one final model, evaluate once on dev
3. Level 2: plug the selected schema into an LLM and compare SQL execution accuracy vs the full schema

Each feature script saves `outputs/data/feat_*_<split>.parquet`; steps 05 and 09 merge them automatically.

The first run of step 7 reads every SQLite database (the two biggest take the longest) and
caches the values in `outputs/data/values_<split>.pkl`. Use `--rebuild-values` to refresh it.

**macOS:** if `import lightgbm` fails with a `libomp` error, run `brew install libomp`.
