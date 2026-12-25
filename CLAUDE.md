# CLAUDE.md: text-to-SQL project, level 1 (schema ranker)

## Who / why
Shreyas (IISc M.Tech CDS) is building a portfolio project: a text-to-SQL "analyst agent".
**Main focus is the ML/DS parts, not LLM or LangChain work.** The LLM is treated as a frozen
component; all the cleverness goes into the data, ML models and statistics around it.

## The system (levels a question passes through)
0. Data foundation: database + questions with known answers
1. **Find relevant tables/columns: ML ranking model (THIS FOLDER, current focus)**
2. LLM writes SQL (frozen model, we only design its input)
3. Run and repair (simple own loop, max 1 repair; no LangChain)
4. Judge: failure predictor (LightGBM classifier + calibration, trained on logged agent runs)
5. Decide: route to bigger model / ask user (threshold tuned on cost–accuracy curve)
6. Deliver answer (minimal Streamlit demo)
7. Measure: paired bootstrap CIs, McNemar tests, ablations, error taxonomy

Plan: run the LLM once over BIRD and cache everything to Parquet; all ML work then runs offline.

## Data decisions
- Train on BIRD **train**, test once on BIRD **dev** (they use different databases)
- Start development on BIRD dev only (small, 11 DBs) until the pipeline works
- Final case study / demo: IPL database
- Optional extra held-out test: LiveSQLBench Base-Lite (SQLite), SELECT tasks only
- **Always split by database** (GroupKFold on db_id), never by question: avoids schema leakage

## Level 1 design (schema ranker)
- Task: learning-to-rank. Group = one question; items = every column of its database
- Labels: parse gold SQL with sqlglot → columns used = 1 (handles aliases, bare columns,
  subqueries, backtick names, COUNT(*), strings in double quotes)
- Model (later): LightGBM `LGBMRanker`, objective lambdarank, groups = columns per question
- Planned features: BM25 (question vs column name + description), fuzzy name match,
  evidence-text match (kept separate), value match (question n-grams in column values),
  numeric range match, frozen sentence-embedding similarity, PK/FK/type, table size,
  FK degree, table-context (best sibling score, FK to a high-scoring table),
  within-question rank/z-score normalisation, column-usage prior
- After ranking: top-k + fill FK join paths (BFS on FK graph) + add primary keys
- Headline metric: **FullCov@k** (all gold columns in top-k), plus Recall@k and avg columns shown
- Baselines: random (done), BM25-only, embedding-only, full schema; ablations by feature group;
  report with and without BIRD's evidence hint

## Current status
Done (no model trained yet), all scripts run on real BIRD dev:
- `00_download_bird.sh`: download + unzip BIRD (dev; `train` arg for train)
- `01_explore_questions.py` … `05_make_splits.py`: exploration, labels, candidate table,
  random baseline, leakage-free folds, preview of (X, y, group) arrays
- Real BIRD dev downloaded; `01` and `03` run on it. Labels hand-checked (50 random + all
  ambiguous/unresolved): correct after fixing a scope bug (subquery bare columns were also
  resolved against the outer query's tables → 12 false-positive labels). 2 remaining
  "ambiguous" (#955, #1011, CTE outer queries) have correct labels. 34 "unresolved" are all
  subquery/CTE/computed aliases, harmless.
- Open design question: join-key columns are a big share of gold labels; consider also
  reporting FullCov@k on non-key columns since FK/PK fill is added after ranking

- Graded labels (done in 03/04): `label_graded` 2 = content column, 1 = join-only (only inside
  JOIN ... ON, detected by climbing the sqlglot tree), 0 = unused. BIRD dev: 65% content / 35% join-only.
  Train on `label_graded`; headline ranker metric = FullCov@k on CONTENT columns
  (`common.evaluate_ranking(cand, score_col, ks, gold="content")`); join keys come from FK fill later.
- `common.load_descriptions` now also keeps BIRD's expanded column name (A3 → "region") and any
  text spilled into "Unnamed: N" CSV columns (trailing-comma quirk, e.g. financial/account.csv frequency).
- `06_features_bm25.py` + `text_features.py` (tokenizer, column documents, BM25 with explain) done.
  Features saved to `outputs/data/feat_bm25_<split>.parquet` (keyed by question_id, table, column):
  bm25_q, bm25_ev, bm25_qe, bm25_name_q, bm25_name_ev, plus *_rank and *_z within question.
  BIRD dev, content-only: random FullCov@20 = 0.19, best BM25 (bm25_qe) FullCov@20 = 0.81,
  median k to cover all content = 6 (random: 48). 5% of content gold columns have zero word
  overlap: mostly value mentions (names, places) → next feature.
- Stop-word list includes BIRD evidence boilerplate (contain, data); tune only on BIRD train.

- `07_features_values.py` + `value_index.py` done. Reads ≤10k distinct values per column (strings
  >60 chars = free text, skipped), cached in `outputs/data/values_<split>.pkl` (`--rebuild-values`).
  Matches question/evidence 1–6 word phrases, quoted strings and numbers against values.
  Features in `feat_values_<split>.parquet`: val_q_exact, val_q_words, val_q_spec (1/#cols with value),
  val_q_n, val_ev_exact, val_quoted, num_exact, num_spec, num_in_range, year_in_dates, plus column
  profile col_log_distinct, col_is_numeric, col_is_long_text, col_truncated.
  Tested in the cloud on 9/11 dev DBs (european_football_2 and codebase_community too big to copy):
  val_quoted lift 42×, val_q_exact 18×; value matches cover 62% of BM25's blind spot. A hand-made
  "value matches first" rule barely beats BM25 (noisy words: 'all', 'normal', 'set') → needs the model.
- `05_make_splits.py` merges every `feat_*_<split>.parquet` automatically (29 features now).

- `08_features_table.py` done → `feat_table_<split>.parquet` (15 features): val_best (max of step-7
  signals), tbl_max_bm25, tbl_max_other_bm25, tbl_max_val, tbl_max_other_val, tbl_rank_bm25,
  tbl_name_in_q, col_rel_bm25, key_partner_max_bm25/_val (table at the other end of a PK/FK),
  key_both_ends_bm25/_val = min(own table, partner table) (join needed only if BOTH tables matter;
  fixes hub tables like account), tbl_nbr_max_bm25, tbl_degree, tbl_n_cols.
  Dev: join-only gold keys have median BM25 rank 10 (content: 3). Among key columns,
  key_both_ends_bm25 is the best single score (FullCov@2 0.39 vs bm25 0.31). Tables: ranking by best
  column BM25 gives TableCov@2 0.69, @3 0.84 (random 0.15 / 0.35).
- `show_question.py --qid N`: prints all rows × all columns of one question in panels by feature
  group, saves outputs/data/question_N_<split>.csv.
- X was: 2 (is_pk, is_fk) + 13 BM25 + 14 values + 15 table = 44 features (58 with 08b). Feature engineering done
  for now. User asked NOT to write training code yet; next they want a recap of everything so far.

- `09_train_ranker.py` done: 5-fold CV by database; inside each round an inner GroupShuffleSplit
  (20% of training DBs) for early stopping (NDCG@10, patience 100), then refit on all training folds
  with best_iteration and score the held-out fold → `oof_scores_<split>.parquet`. Trains LGBMRanker
  (lambdarank, label_gain [0,1,3], truncation 20, lr 0.05, 15 leaves, min_child 30, ff/bagging 0.8)
  and a pointwise LGBMClassifier (label>0) the same way. Models in outputs/models/.
  Helpers added to common.py: load_training_table(split), ndcg_at_k(cand, score_col, k).
- `10_evaluate.py` done. Dev OOF results (content columns): FullCov@10 bm25 0.663 → pointwise 0.751
  → LambdaRank 0.809; all gold FullCov@10 0.387 → 0.721; NDCG@10 0.774 → 0.860; k for 90% content
  coverage 36 → 17. Paired bootstrap LambdaRank−bm25 +0.146, CI by DB [+0.095, +0.200]; McNemar
  256 vs 32 discordant, p≈1e-44; better on 10/11 DBs (toxicology tied at 1.0). Table coverage similar
  to bm25 at k=1 (0.22), better at k≥2. Feature gain: BM25 71%, table 21%, values 6%, keys 2%.
  Caveat: dev only (11 DBs, also used for feature design) → indicative; real test needs BIRD train.

- `ranker.py`: shared CV training (`cv_train(df, features, kind)`), params, early stopping; supports
  LightGBM's old eval_set and new (≥4.7) eval_X/eval_y APIs. 09 uses it (results identical to before).
- `--no-evidence` flag (common.parse_args → args.tag = "<split>_noev"): 06–08 blank the evidence and write
  feat_*_<split>_noev; 09/10 read/write *_noev files. load_training_table(split, tag).
- `11_ablations.py` done (dev, FullCov@10 content; Δ vs full 0.809, CI by DB): − keys −0.027 [−.051,−.005];
  − BM25 −0.023 [−.033,−.013]; − values −0.011 [−.021,.000]; − table −0.041 [−.063,−.020] and all-gold
  coverage 0.721→0.504; BM25+keys only 0.699; no evidence 0.668 (bm25_q baseline 0.480, so the model's
  gain is LARGER without hints: +0.188 [+.111,+.260]). Every group helps; table context most; values
  least on top of the rest. Losing evidence costs 0.02–0.24 per DB.

- ranker.py now deterministic (deterministic=True, force_row_wise=True) and cv_train(params_override=).
- `12_seed_stability.py` done: 5 seeds → FullCov@10 content 0.805 ± 0.003 (NDCG ±0.0006); seed
  ensemble gives no gain → single model. Mac-vs-cloud differences (~0.005) are within noise.
- `schema_select.py` + `13_schema_fill.py` done: top-k → tables → shortest FK paths (bridge tables +
  join keys) → + PKs. Dev, model: k=10 → all-gold coverage 0.721 (top-k) → 0.794 (+fill) → 0.816 (+PKs),
  13.2 cols avg; chosen k=20 for 90% target → 0.919 coverage, 22.6 cols. BM25 needs k=30 / 33.6 cols for
  0.912. Saves outputs/data/selected_schema_<tag>.parquet (columns/tables per question; for level 2).
- `14_error_analysis.py` done: 125/1534 questions (8.1%) not fully covered, 177 missed columns: outranked
  52%, near miss (≤k+5) 24%, no signal 12%, table not chosen 8%, undeclared FK join 3%. formula_1 (33%)
  and california_schools (27%) produce 65% of misses. Many "content" misses are id columns used in
  IN (subquery) — semantically joins. Exports outputs/data/errors_<tag>.csv with manual_label column.
- Level 1 (schema ranking) pipeline is COMPLETE on dev. User wants BIRD train afterwards (planned:
  build value cache + small files on Colab/cluster via an export script, ~40 GB data stays remote).

- Roles + COUNT relabel (03/04): each gold column gets a role (priority filter > sort > group > display >
  other > count > join); `labels.gold_roles` ("table.col=role"), `candidates.gold_role`. COUNT(col)-only
  columns (not COUNT(DISTINCT)) are now label 1 like join-only. Dev roles: join 35%, filter 32%, display
  23%, count 5%, sort 3%, group 2%; content 59.7%. Content metrics before/after are NOT comparable
  (bm25_qe FullCov@10 content 0.663 → 0.744: COUNT(id) columns were hard for BM25). All-gold metrics are.
- `08b_features_answer.py` → feat_answer_<tag>.parquet (14 features): q_who/q_when/q_count/q_superl/q_agg
  (question only), col_name_like/col_date_like/col_numeric_type, ans_*_tbl = intent × kind × tbl_max_bm25,
  ans_name_rank. FEATURE_FILE_ORDER has feat_answer: 3 → 58 features. Lift on target roles 5–36×, but
  ablation "− answer type": FullCov@10 content −0.001 [−.008,+.005]; final coverage (fill+PKs) k=15
  +0.009 [+.004,+.016], k=20 +0.002 [−.002,+.007]; display coverage unchanged (0.957 vs 0.955). Kept, ~no gain.
- After relabel + 08b (dev): LambdaRank FullCov@10 content 0.831 (bm25 0.744), NDCG@10 0.866; final
  schema k=20 → 0.917 all-gold coverage, 22.8 cols (macro over DBs 0.914; worst formula_1 0.69,
  california_schools 0.70); bm25 needs k=30 / 33.6 cols for 0.914. 13.7 = coverage by role + per DB.
  14 uses stored roles: 127 questions / 180 columns missed; display miss rate 4.2%, filter 3.1%, join 1.4%.

- `export_train_bundle.py` + `colab/colab_export_train.ipynb` + `colab/colab_code.zip`: on Colab/cluster,
  downloads BIRD train, unpacks the inner train_databases.zip, then ONE DB at a time: extract sqlite →
  value_index.read_database_values → part pickle in --out (Drive, resumable) → delete sqlite. Merges to
  outputs/data/values_train.pkl, packs data/bird/train/**/*.json|csv|sql + the pickle + manifest into
  bird_train_bundle.tar.gz (extract at project root). Tested end-to-end on a fake 3-DB train.zip built from
  dev; 03–08b run with --split train with no SQLite present. Plan: features frozen; train on BIRD train
  (grouped CV), score dev ONCE as held-out test (needs a 15_test_on_dev.py).

- `15_test_on_dev.py` + `ranker.fit_final()`: trains one LambdaRank on all train DBs (trees by early stopping on
  20% of train DBs), k for final schema chosen on train OOF (oof_scores_train from 09 --split train, fill+PKs,
  --target 0.90). Scores dev once: ranking table incl. dev-CV estimate, bootstrap by DB + McNemar vs bm25,
  final coverage micro/macro/per role/per DB, learning curve (5/10/20/40/all train DBs × 3 repeats),
  importance. Saves test_scores_dev, test_results_dev.csv, selected_schema_test_dev.parquet (→ level 2),
  models/final_ranker_train.txt. Code-tested on a fake train of 8 renamed dev DBs (numbers meaningless).
  Rule: don't tune on its output; if anything changes after seeing it, dev is no longer clean.

- Fixed: schema_select BFS started from a set → bridge-table choice depended on PYTHONHASHSEED (±0.2 pts
  run to run). Now deque(sorted(sources)) and sorted PK loop → deterministic. Held-out numbers after fix
  (with hints): model k=15 → 88.9% @17.8 cols, macro 87.7%; bm25 k=25 → 88.9% @29.9. No hints: model k=30 →
  92.4% @30.5; bm25 k=30 → 80.4% @32.8. Ranking (no hints): model FullCov@10 content 0.720 vs bm25_q 0.520,
  +0.199 [+0.136,+0.254]. Write-up doc: https://claude.ai/artifact/3PUghVHT7pKFxig93zfjnm

- LEVEL 2 (16–19 + llm_client.py). Azure for Students: only regions koreacentral, eastasia, austriaeast,
  indiasouthcentral, indonesiacentral allowed. Foundry resource shreyas-sql-foundry-kr (Korea Central),
  project text-to-sql-proj, deployment gpt-4.1-mini (2025-04-14) Global Standard, 200k TPM, 200 RPM,
  NoAutoUpgrade, retires 2027-04-14. Endpoint is the v1 API: OpenAI(base_url=.../openai/v1/). Key in .env
  (gitignored). python-dotenv needs load_dotenv(path) when run from stdin. Model wraps SQL in ```sql fences
  → llm_client.extract_sql strips them.
- 16: conditions full / ours (k from train, 15 with hints) / ours_plus (k+5) / bm25 (its train k, 25) /
  oracle (gold cols + fill). CREATE TABLE text with descriptions, value notes, 3 sample values. promptdev =
  debit_card_specializing + superhero (193 q); test = other 9 DBs (1,341 q). Test avg: full 82.4 cols ~2.7k
  tokens; ours 18.1 cols cov 87.9%; ours_plus 22.6 / 91.8%; bm25 30.5 / 87.3%; oracle 5.7. Est. total
  A+B+C ≈ 9k calls, ~10M input tokens, ~$5 at $0.40/$1.60 per M.
- 17: cache key = (model tag, messages, params, repeat), NOT condition → identical prompts share answers.
  Asks before spending unless --yes. 18: BIRD set comparison; pred timeout max(30 s, 3× gold time); gold
  timeout 180 s; gold results cached in gold_results_dev.pkl. 19: paired, DB bootstrap, McNemar,
  coverage split (EX|covered vs full on same questions; EX|missed). Verified in cloud: gold → 100% EX,
  gold-if-covered → EX = coverage with 0 mismatches; mock server with 429s → retries + cache resume OK.

- LEVEL 2 RESULTS (gpt-4.1-mini, prompt v2, hints, 1,341 test q): full 57.2%, ours 54.9% (−2.3, DB CI −4.0 to
  −0.7, McNemar p=0.01), ours_plus 55.9, bm25 54.2, oracle 65.8. Tokens: full 3,410, ours 960. Loss is all on
  the 12.1% missed questions (EX 15.4% vs full 38.9%); covered: +0.6 n.s. Full dev (1,534): full 60.0%.
  Noise sd 0.4 pts. Perfect coverage router 57.7% @1,326 tokens; best two-way (whichever right) 61.1%.
- ROUTING: shelved as future work (2026-12-25); scripts 20–22 removed. Idea: predict a schema miss
  before the LLM call and send those questions with the full schema. Prototype lesson: a miss-only
  label caps gains near the perfect coverage router; real upside needs an LLM-correctness label.
- EMBEDDINGS (20–21, started 2026-12-25): 20 = bge-small-en-v1.5 cosines (q, q+ev, ev) + rank/z + table max/rank,
  12 features, saved as emb_feat_<tag>.parquet (NOT feat_*, so 09–15 and level 2 stay frozen). 21 = pre-registered
  test: final coverage @k=15 on train OOF, improved iff DB-bootstrap CI > 0 AND gain ≥ +1.0 pt (≈ +0.45 EX via
  60.3−15.4); also a win if k for 90% drops ≥ 2; dev once as sign check. '--model lsa' = offline TF-IDF+SVD
  stand-in, only for testing code in the cloud (HF blocked there).

- EXTERNAL DATASETS (23–25 + sql_exec.py): written 2026-12-25, never run, DELETED 2026-12-26 at the user's request
  (KaggleDBQA / Spider2-Lite de-scoped). Kept: llm_client reasoning-model + managed-compute support, 26_compare_models.py,
  prompt_builder.py (now unused; 16 keeps its own copy of the prompt code).
- QWEN3-CODER RESULT (2026-12-26): GPT-6 Luna / GPT-5.4 mini+nano not deployable (student quota 0); deleted the
  gpt-4.1-mini deployment (recreate same name → cache reused). Ran qwen3-coder-30b-a3b-instruct-fp8 on Foundry
  managed compute (1×H100, $7.91/h, ~68–82 min ≈ $9–11; only ~8 parallel requests → slow), all 11 dev DBs × 5
  conditions, 0 errors. EX full-dev (1,534): full 62.8 / ours 61.0 / ours_plus 62.0 / bm25 60.6 / oracle 71.2
  (gpt-4.1-mini 60.0/57.8/58.8/57.5/67.9). Qwen − gpt +2.8 to +3.3 every condition (p≤0.012). Pruning cost
  replicates: test ours−full −2.2 (CI −3.8..−0.3, p 0.026) vs −2.3 for gpt. Qwen+ours vs gpt+full: +1.0 (n.s.).

Next: hand-label errors CSV; BIRD train run (export_train_bundle.py on Colab/cluster); then level 2.

## Code conventions (user's preference)
- Build step by step; **one file per section**, numbered `NN_name.py`, run in order
- **Lots of visual output** so the user understands each step: rich tables, printed schemas,
  highlighted SQL, worked examples, plots saved to `outputs/figures/`, and a short
  "what this means" panel after each result (helpers in `common.py`: `header`, `explain`,
  `print_df`, `print_schema`, `print_sql`, `save_fig`)
- Shared loaders/metrics live in `common.py`; paths/settings in `config.py`
- Every script takes `--split dev|train`; intermediate tables go to `outputs/data/*.parquet`
- Explain before building big pieces; the user wants to understand, not just get code
- Render math as display LaTeX blocks in explanations
