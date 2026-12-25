# Learned schema pruning for text-to-SQL

**Send an LLM only the database columns it needs, and keep its accuracy.** A LightGBM learning-to-rank
model picks the relevant columns of an unseen database for each question. On the BIRD benchmark it cuts
the prompt by **70%** for about **2 points** of SQL accuracy, and the same trade-off holds for two very
different LLMs (gpt-4.1-mini and the open Qwen3-Coder-30B).

![Accuracy vs prompt size for both models](images/level2_accuracy_vs_tokens.png)

## Results at a glance

All numbers are on BIRD dev (11 databases, 1,534 questions), which the ranker never saw in training.

| | Result |
|---|---|
| **Column ranking (level 1)** | Our ranker puts every needed column in its top 10 for **84.9%** of questions, against 74.4% for BM25 (NDCG@10 0.882 vs 0.786) |
| **Schema size** | At k = 15 the final schema covers every gold column for **88.9%** of questions with **17.8 columns** (35% of the database); BM25 needs 29.9 columns for the same coverage |
| **Without hints** | Without BIRD's evidence hints (as with real users): 92.4% coverage at 30.5 columns vs 80.4% for BM25 |
| **LLM accuracy (level 2)** | Our 15-column schema: **−1.8 / −2.2 points** of execution accuracy vs the full schema, with **70% fewer prompt tokens** (Qwen3-Coder / gpt-4.1-mini) |
| **Where the loss comes from** | Only from the 11% of questions where the schema misses a column; when it covers them, accuracy matches the full schema |
| **Ceiling** | A perfect schema (oracle) is **+8 points above** the full schema with 13% of the tokens |
| **Model comparison** | Qwen3-Coder-30B-A3B beats gpt-4.1-mini by **+2.8 to +3.3 points** under every schema (p ≤ 0.012); Qwen with our pruned schema matches gpt-4.1-mini with the full schema |
| **A negative result** | Adding sentence-embedding features to the ranker failed a test fixed in advance (+0.63 points of coverage, needed +1.0) |

## The problem

Text-to-SQL systems put the database schema into the LLM's prompt. Real databases have dozens to
thousands of columns, so the schema dominates the prompt: in BIRD a full schema averages about 3,100
tokens, against ~100 for the question. Long prompts cost money and latency, and irrelevant columns distract the
model. **Schema pruning** (also called schema linking) keeps only the columns the query needs. The risk:
drop one needed column and the LLM cannot write the right query.

This project treats pruning as a **learning-to-rank** problem, measures it honestly (whole databases held
out, one look at the test set), and then measures what it does to a real LLM's accuracy.

## How it works

```mermaid
flowchart LR
    Q["Question<br/>(+ evidence hint)"] --> F
    DB[("Database<br/>~76 columns")] --> F
    subgraph L1["Level 1: schema ranker"]
        F["58 features per column<br/>BM25 · value matches · table context · answer type"] --> R["LightGBM LambdaRank<br/>trained on BIRD train"]
        R --> K["top-k columns<br/>+ foreign-key join paths + primary keys"]
    end
    K --> P["Prompt: CREATE TABLE statements<br/>for the kept columns"]
    subgraph L2["Level 2: does it help an LLM?"]
        P --> LLM["Frozen LLM<br/>gpt-4.1-mini / Qwen3-Coder"]
        LLM --> SQL["SQL"] --> EX["Run on SQLite,<br/>compare with the gold result"]
    end
```

**Data.** [BIRD](https://bird-bench.github.io): 9,428 training questions over 69 databases, and 1,534 dev
questions over 11 *different* databases. Each question has a gold SQL query and usually an "evidence"
hint written by annotators.

**Labels.** The gold SQL is parsed with `sqlglot` (aliases, subqueries, quoted names) to find which columns
it uses, and how: filter, display, sort, group, join key or `COUNT`. Content columns (filter, display, sort,
group) get label 2, join-only columns label 1, the rest 0.

**Features** (58 per question × column):

| Group | Examples |
|---|---|
| BM25 | question / evidence / both vs the column's name and description, with ranks and z-scores within the question |
| Values | does a word, number or quoted string in the question appear among the column's actual values |
| Table context | the best score in the column's table, foreign-key partners, "both ends of this join look relevant" |
| Answer type | the question asks who / when / how many / highest; the column looks like a name, date or number |
| Keys | primary key, foreign key |

**Model.** LightGBM LambdaRank, one query group per question. Every split holds out *whole databases*, so
the model is always scored on databases it has never seen; trees and k are chosen on train only. The top-k
columns are then completed with the foreign-key paths that join their tables, plus primary keys.

## Level 1: ranking columns of unseen databases

![Column ranking: our ranker vs BM25 vs random](images/level1_ranking.png)

| BIRD dev, trained on BIRD train | NDCG@10 | All content columns in top 5 | in top 10 | in top 20 | k for 90% of questions |
|---|---|---|---|---|---|
| Random | 0.152 | 2.1% | 10.7% | 20.9% | 102 |
| BM25 (question + hint) | 0.786 | 55.9% | 74.4% | 85.5% | 30 |
| **Our ranker** | **0.882** | **66.8%** | **84.9%** | **93.5%** | **15** |

The final schema adds join paths, so the right measure is coverage of *every* gold column against the
number of columns sent:

![Final schema size vs coverage](images/level1_final_schema.png)

| Final schema | k | Questions with every gold column | Columns shown | Share of database |
|---|---|---|---|---|
| **Our ranker** (k chosen on train) | 15 | **88.9%** | **17.8** | 35% |
| BM25 at its own train-chosen k | 25 | 88.9% | 29.9 | 53% |
| BM25 at our k | 15 | 82.5% | 21.8 | 41% |
| Our ranker, **no evidence hints** | 30 | **92.4%** | 30.5 | 55% |
| BM25, no evidence hints | 30 | 80.4% | 32.8 | 57% |

Retraining with 5 random seeds moves NDCG@10 by a standard deviation of 0.0006 and FullCov@10 by
0.3 points, so the gaps above are far larger than training noise.

## Level 2: what pruning does to an LLM's accuracy

Every dev question is sent to a frozen LLM under five schemas. The prompt wording, model and settings are
fixed; only the schema changes. Accuracy is **execution accuracy (EX)**: the predicted SQL returns the same
rows as the gold SQL.

| Schema in the prompt | What it is |
|---|---|
| full | every column of the database (the usual default) |
| ours, k = 15 | our ranker's top 15 + join paths + primary keys |
| ours, k = 20 | the same with 5 more columns |
| BM25 | BM25's top 25 + join paths (about the same coverage as ours, more columns) |
| oracle | exactly the gold columns + join paths (perfect selection; an upper bound) |

The prompt (CREATE TABLE statements with a short comment per column) was developed on 2 of the 11 dev
databases and then frozen before the other 9 were run.

| Schema | Qwen3-Coder: prompt tokens (% of full) | Qwen3-Coder: EX (Δ vs full) | gpt-4.1-mini: prompt tokens (% of full) | gpt-4.1-mini: EX (Δ vs full) | Qwen − gpt (95% CI, p) |
|---|---|---|---|---|---|
| full | 3,423 (100%) | 62.8% | 3,131 (100%) | 60.0% | +2.8 (+0.7 to +5.0, 0.012) |
| **ours, k = 15** | **1,012 (30%)** | **61.0% (−1.8)** | **931 (30%)** | **57.8% (−2.2)** | +3.2 (+1.2 to +5.2, 0.002) |
| ours, k = 20 | 1,212 (35%) | 62.0% (−0.8) | 1,115 (36%) | 58.8% (−1.2) | +3.2 (+1.2 to +5.3, 0.003) |
| BM25 | 1,553 (45%) | 60.6% (−2.2) | 1,426 (46%) | 57.5% (−2.5) | +3.1 (+1.2 to +5.1, 0.002) |
| oracle | 453 (13%) | 71.2% (+8.4) | 424 (14%) | 67.9% (+7.9) | +3.3 (+1.2 to +5.1, 0.001) |

*BIRD dev, 1,534 questions, the same prompts for both models. Prompt tokens are each model's own count
(Qwen's tokenizer counts the same text as ~9% more). Both models answer in ~50 output tokens. On the 9
held-out databases, ours − full is −2.2 points for Qwen (95% CI −3.8 to −0.3, p = 0.03) and −2.3 for
gpt-4.1-mini (CI −4.0 to −0.7, p = 0.01).*

![Accuracy on covered vs missed questions](images/level2_coverage_split.png)

### What the results show

1. **Pruning is a general cost lever.** Two very different models (a closed GPT model and an open
   mixture-of-experts model) show the same trade-off: 30% of the tokens costs about 2 points, 35% about 1.
2. **Missed columns cause the loss, not the shorter prompt.** When the 15-column schema holds every gold
   column, both models do as well as with the full schema. On the questions where it misses one, both
   mostly fail. Each point of coverage is worth roughly 0.45 points of accuracy, so better recall at
   level 1 is the lever.
3. **A precise schema beats the full schema.** The oracle is ~8 points *above* the full schema with 13% of
   the tokens: irrelevant columns distract the model. Better selection can go above the full schema, not
   only close to it.
4. **The learned ranker beats BM25 on both models**: higher accuracy with fewer tokens.
5. **A better model and pruning trade against each other.** Qwen with our 15-column schema (1,012 tokens,
   61.0%) matches gpt-4.1-mini with the full schema (3,131 tokens, 60.0%; +1.0, CI −1.1 to +3.1).
6. **The best k depends on how you pay.** Per-token APIs save linearly (k = 20 is the safe default, k = 15
   the cheap one); a self-hosted GPU is billed per hour, so shorter prompts save only through throughput.

## A negative result: embedding features

Would meaning-based matching help where BM25's word matching fails ("female" vs a `gender` column)?
Each column and question was embedded with `BAAI/bge-small-en-v1.5`, adding 12 features. The rule was
written **before** running: improved only if final-schema coverage at k = 15 on BIRD train (out-of-fold)
gains at least 1.0 point *and* its 95% interval by database is above 0.

![Embedding features: coverage gain by k](images/embedding_ablation.png)

| Measure | 58 features | + 12 embedding features | Change |
|---|---|---|---|
| Coverage at k = 15, train out-of-fold (9,428 questions) | 91.1% | 91.8% | +0.63 (95% CI by database −0.15 to +1.46) |
| Coverage at k = 15, dev, scored once (1,534 questions) | 88.9% | 89.6% | +0.72 (95% CI −0.1 to +1.7) |

**Verdict: no improvement.** The gain is real per question (164 rescued vs 105 lost, McNemar p = 0.0004)
but too small and too uneven across databases. Embeddings alone rank worse than BM25 (FullCov@10 0.59 vs
0.78), and 93% of training questions carry a hint that already names the column. The gain is larger at
small k, but k = 15 was fixed in advance. The features are kept out of the main pipeline.

## Limitations

- One benchmark (BIRD dev, 11 databases): intervals computed by database are wide.
- One run per model; run-to-run noise was measured for gpt-4.1-mini only (sd 0.4 points).
- The prompt wording was developed with gpt-4.1-mini, which if anything favours it.
- The ranker uses BIRD's column descriptions and evidence hints when available; the no-hint result above
  is the realistic setting for most real users.

## Future work

- **Cross-encoder for better recall**: fine-tune a small encoder that reads the question and one column
  together, and stack its out-of-fold score into the ranker.
- **Decoder schema linker**: a small LLM reads the question and the whole schema and scores every column
  in one pass, with a probability threshold instead of a fixed k.
- **Routing**: predict when the pruned schema misses a column and send those questions with the full schema.

## Reproducing

### Setup

```bash
git clone https://github.com/shreyas-dharmatti95/text-to-sql && cd text-to-sql
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash 00_download_bird.sh               # BIRD dev → data/bird/
```

If the download link fails, get the dev set from https://bird-bench.github.io and unzip it anywhere inside
`data/bird/` (also unzip `dev_databases.zip` inside it). **macOS:** if `import lightgbm` fails with a
`libomp` error, run `brew install libomp`.

**BIRD train** is ~40 GB of SQLite. The pipeline only needs each column's distinct values plus small JSON
files, so `colab/colab_export_train.ipynb` builds a small bundle on Google Colab (CPU): run all cells,
upload `colab/colab_code.zip` when asked (rebuild it with
`cd colab && zip -j colab_code.zip ../config.py ../common.py ../text_features.py ../value_index.py ../export_train_bundle.py`),
download `bird_train_bundle.tar.gz` and extract it into the project folder. On a cluster:
`python export_train_bundle.py --out ~/bird_bundle`.

**LLM access** (level 2): a `.env` file in the project folder (never committed):
```
AZURE_OPENAI_BASE_URL=https://<resource>.services.ai.azure.com/openai/v1/
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_DEPLOYMENT=gpt-4.1-mini
```
Other providers: `--provider ollama` (local, e.g. `--model qwen2.5-coder:7b`) or `openai_compat`
(OpenRouter and similar). Every answer is cached on disk, so re-running never pays twice. Free pipeline
checks first: `--provider gold` must give 100% EX; `--provider gold-if-covered` must give EX = coverage.

### Commands

```bash
# Level 1 on dev: design, cross-validation, ablations, seed stability, error analysis
for s in 03_extract_labels 04_build_candidates 05_make_splits 06_features_bm25 07_features_values 08_features_table 08b_features_answer 09_train_ranker 10_evaluate 11_ablations 12_seed_stability 13_schema_fill 14_error_analysis; do python $s.py || break; done

# Level 1 on train, then the held-out test (add --no-evidence to 06–09 and 15 for the no-hint run)
for s in 03_extract_labels 04_build_candidates 05_make_splits 06_features_bm25 07_features_values 08_features_table 08b_features_answer 09_train_ranker; do python $s.py --split train || break; done && python 15_test_on_dev.py

# Embedding features (pip install sentence-transformers), rule fixed in advance
python 20_embed_features.py --split train && python 20_embed_features.py && python 21_embed_compare.py

# Level 2 with gpt-4.1-mini
python 16_build_prompts.py
for set in promptdev test; do python 17_generate_sql.py --provider azure --set $set --yes && python 18_execute_and_score.py --provider azure --set $set; done
python 19_analysis.py --provider azure

# Second model: Qwen3-Coder on Azure Foundry managed compute (1 × H100; delete the deployment after step 17)
export AZURE_OPENAI_WORKERS=48 AZURE_OPENAI_RPM=10000 AZURE_OPENAI_TPM=50000000
M=qwen--qwen3-coder-30b-a3b-instruct-fp8
for set in promptdev test; do python 17_generate_sql.py --provider azure --model $M --set $set --yes; done
for set in promptdev test; do python 18_execute_and_score.py --provider azure --model $M --set $set; done
python 19_analysis.py --provider azure --model $M && python 26_compare_models.py

# The charts in this README
python make_readme_figures.py
```

Every script prints its tables and explanations as it runs and saves plots to `outputs/figures/` (add
`SHOW=1` in front to pop them up) and tables to `outputs/data/`. Scripts take `--split dev` (default) or
`--split train`; `--no-evidence` ignores BIRD's hints and tags outputs `_noev`.

### What each step does

| Step | Script | What it does |
|---|---|---|
| 00–02 | `00_download_bird.sh`, `01_explore_questions.py`, `02_explore_schemas.py` | Download BIRD; look at questions, hints, gold SQL, schemas and real rows |
| 03 | `03_extract_labels.py` | Gold SQL → gold columns and their roles (the labels) |
| 04–05 | `04_build_candidates.py`, `05_make_splits.py` | One row per (question, column); folds that hold out whole databases |
| 06–08b | `06_features_bm25.py`, `07_features_values.py`, `08_features_table.py`, `08b_features_answer.py` | The four feature groups |
| 09–10 | `09_train_ranker.py`, `10_evaluate.py` | LambdaRank with cross-validation; coverage curves, paired bootstrap CIs, McNemar |
| 11–12 | `11_ablations.py`, `12_seed_stability.py` | Feature-group and no-hint ablations; noise from random seeds |
| 13–14 | `13_schema_fill.py`, `14_error_analysis.py` | Ranked columns → final schema; every missed column with its cause |
| 15 | `15_test_on_dev.py` | **The held-out test**: train on BIRD train, choose trees and k on train, score dev once |
| 16–19 | `16_build_prompts.py`, `17_generate_sql.py`, `18_execute_and_score.py`, `19_analysis.py` | Level 2: prompts, LLM calls (cached, rate-limited), execution scoring, analysis with CIs |
| 20–21 | `20_embed_features.py`, `21_embed_compare.py` | Embedding features and their test with the rule fixed in advance |
| 26 | `26_compare_models.py` | Every model × schema on the same questions: accuracy, tokens, cost, paired tests |

### Code layout

```
config.py               paths and settings
common.py               loaders (questions, schemas, descriptions), printing, ranking metrics
text_features.py        tokenizer, column documents, BM25
value_index.py          distinct values per column (cached), phrase / quote / number matching
ranker.py               cross-validated LightGBM training (shared by steps 09, 11, 12, 15, 21)
schema_select.py        foreign-key graph and join paths: ranked columns → final schema
llm_client.py           LLM providers, disk cache, rate limits, retries, reasoning-model settings, prices
make_readme_figures.py  the charts in this README
show_question.py        every candidate row of one question, for debugging
export_train_bundle.py  builds the small BIRD-train bundle (Colab / cluster)
```
