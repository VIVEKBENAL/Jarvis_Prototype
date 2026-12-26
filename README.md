# JARVIS

JARVIS is a persistent, typed, weighted knowledge graph memory and sparse subgraph retrieval engine designed to run alongside an LLM.

## What JARVIS Does

- **Graph Model (`jarvis/models.py`, `jarvis/graph.py`)**: Concepts are normalized nodes (with alias tracking) connected by directed, typed, weighted edges.
- **Extraction (`jarvis/llm.py`, `jarvis/extractor.py`)**: Extracts structured `Triple` assertions via an LLM client with automatic deterministic regex fallback (including negation).
- **Sparse Subgraph BFS Querying (`jarvis/query.py`)**: Activates query seed concepts and runs bounded, weight-prioritized breadth-first traversal to retrieve a compact grounded context, with selectable `bfs_mode` (`"stock_bfs"` default, or `"hub_balanced"` for stopword-guarded, plural-stemmed, inverse-degree hub-damped traversal).
- **Dynamic Memory Lifecycle (`jarvis/graph.py`)**: Supports asymptotic reinforcement on repeated assertions/queries, UTC elapsed-time and step-based decay/pruning, and configurable contradiction resolution (explicit negation, antonym relations, exclusive/functional relations).
- **SQLite Persistence (`jarvis/storage.py`)**: Transactional SQLite backend (`schema_version = 3`) with incremental dirty-row saves, UTC ISO-8601 timestamps, atomic rollback, secret stripping, persistent reversible merge history, and schema v1/v2-to-v3 migration.
- **Symbolic Reasoning (`jarvis/reasoning/`)**: Indexed semi-naive forward chaining (`IS_A` transitivity, approved `PART_OF` transitivity, specific-predicate `HAS_PROPERTY` inheritance, Strict Core `SYMMETRIC`), exception/negation/conflict handling, dependency invalidation on edge changes or `unmerge`, separate `derived_facts` storage (never reinforcing stored edges), query `stored`/`derived` labeling with toggle, and `explain(fact)` down to stored edges and source sentences.
- **Entity Merging (`jarvis/merging.py`)**: Reversible `merge_nodes` / `unmerge` (handling self-loops and semantic edge conflicts explicitly), dry-run `propose_merges`, WordNet + SimLex-999 dataset tooling, and `auto_merge=False` by default.

## Setup

### 1. Core + Test Environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

### 2. ML / Entity Merging Environment (Optional)

If you have an NVIDIA GPU, install CUDA-enabled PyTorch first (tested on RTX 4050 with `torch==2.14.1+cu130`):

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -e ".[ml]"
```

Download WordNet data:

```powershell
.\.venv\Scripts\python.exe -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

*(Note: On Windows + CUDA, `HF_DEACTIVATE_ASYNC_LOAD=1` is set automatically in `jarvis/merging.py` and the scripts to avoid multithreaded `safetensors` loading crashes.)*

## Running Tests, Corpus Fetch, and Benchmarks

Run the unit test suite (`96` tests):

```powershell
.\.venv\Scripts\pytest.exe -v
```

Download the Wikipedia source articles (`data/corpus/*.txt`) and build/run Stage 3 end-to-end QA benchmark commands:

```powershell
.\.venv\Scripts\python.exe fetch_corpus.py
.\.venv\Scripts\python.exe -m scripts.build_benchmark
.\.venv\Scripts\python.exe -m scripts.build_benchmark_v2
.\.venv\Scripts\python.exe -m scripts.stage3_benchmark freeze
.\.venv\Scripts\python.exe -m scripts.stage3_benchmark tune-dev --budgets 450 650 850
.\.venv\Scripts\python.exe -m scripts.stage3_benchmark tune-hybrid-dev
```

*(Note: Running live LLM calls in `ingest_corpus.py`, `stage1_judge_merges.py`, or `stage3_benchmark.py run|grade` requires `.env` API credentials — never commit `.env`, `*.db`, or `data/`.)*

Build the word-disjoint WordNet + SimLex-999 splits and run the `all-MiniLM-L6-v2` baseline:

```powershell
.\.venv\Scripts\python.exe -m scripts.phase2_baseline
```

Run validation-only tuning, 3-seed fine-tuning (`42, 43, 44`), and one-time held-out evaluation:

```powershell
.\.venv\Scripts\python.exe -m scripts.phase2_finetune
```

Run the full ~221k train-pool comparison (`MiniLM` vs `all-mpnet-base-v2`, `CosineSimilarityLoss` vs `MultipleNegativesRankingLoss` with hard negatives) and two-stage Cross-Encoder verification:

```powershell
.\.venv\Scripts\python.exe -m scripts.phase2_full_comparison --stage all
```

## Phase 2 Results (`val` precision floor `>= 0.90`)

### 10k Balanced Splits (`all-MiniLM-L6-v2`, 1st `test` evaluation)

Dataset: `10,000` train (`4,000` synonyms, `6,000` hard negatives), `2,500` val, `2,500` test (word-token disjoint, `seed=42`, SimLex-999 excluded from `train`/`val`). Hyperparameters (`CosineSimilarityLoss`, `4` epochs) and decision thresholds were chosen strictly on `val`. Tracked JSON artifacts live in `results/`.

| Benchmark & Model | Threshold | Precision | Recall | F1 | P @ 1-in-20 (`5%`) | False Merges (ant / hyp / sib) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **WordNet `test` — Baseline** (`all-MiniLM-L6-v2`) | `0.85` | `0.9091` | `0.0800` | `0.1471` | `0.4412` | `8` (`1` / `5` / `2`) |
| **WordNet `test` — Fine-tuned** (3-seed mean ± std) | `0.833 ± 0.005` | `0.9270 ± 0.0113` | `0.1970 ± 0.0086` | `0.3248 ± 0.0110` | `0.5034 ± 0.0412` | `12–20` (`0` ant, `7–11` hyp, `5–9` sib) |
| **SimLex-999 (`>= 6.0`) — Baseline** ($\rho = 0.4462$) | `0.85` | `0.8333` | `0.0154` | `0.0303` | `0.3541` | `1` |
| **SimLex-999 (`>= 6.0`) — Fine-tuned** ($\rho = 0.4002 \pm 0.0066$) | `0.833 ± 0.005` | `0.8878 ± 0.0185` | `0.0720 ± 0.0096` | `0.1330 ± 0.0164` | `0.4680 ± 0.0444` | `2–4` |

### Full ~221k Train Pool & Two-Stage Cross-Encoder Pipeline (2nd `test` evaluation)

All model, loss, epoch, and threshold choices were made strictly on `val` (`2,500` pairs) at `precision >= 0.90`, followed by a single final `test` evaluation (`results/phase2_full_pipeline_report.json`):

| Stage / Pipeline | Split | Threshold(s) | Precision | Recall | F1 | P @ 1-in-20 | False Merges (ant / hyp / sib) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `MiniLM` + `CosineSimilarityLoss` (ep 2) | `val` | `0.92` | `0.9006` | `0.1450` | `0.2498` | `0.4171` | `16` (`14` / `0` / `2`) |
| `MiniLM` + `MNRL` (hard negs, ep 2) | `val` | `0.87` | `0.9159` | `0.0980` | `0.1771` | `0.4623` | `9` (`4` / `4` / `1`) |
| `MPNet` + `MNRL` (hard negs, ep 1) | `val` | `0.78` | `0.9009` | `0.2090` | `0.3393` | `0.4177` | `23` (`11` / `7` / `5`) |
| `MPNet` + `CosineSimilarityLoss` (ep 2, val winner) | `val` | `0.75` | `0.9110` | `0.3070` | `0.4592` | `0.4469` | `30` (`22` / `5` / `3`) |
| Two-Stage (`MPNet` + `CE ep 3`, val winner) | `val` | `0.55` / `0.20` | `0.9032` | `0.3920` | `0.5467` | `0.4242` | `42` (`18` / `14` / `10`) |
| **Single-stage `MPNet` (`CosineSimilarityLoss`)** | `test` *(2nd eval)* | `0.75` | `0.9125` | `0.3440` | `0.4996` | `0.4514` | `33` (`23` / `5` / `5`) |
| **Whole Two-Stage (`MPNet` + `CrossEncoder`)** | `test` *(2nd eval)* | `0.55` / `0.20` | `0.8973` | `0.4280` | `0.5796` | `0.4081` | `49` (`27` / `16` / `6`) |

## Current Limitations

- **Recall vs. sparse-graph precision**: Training on all `221,420` pairs with `all-mpnet-base-v2` + Cross-Encoder verification lifted `test` recall from `8.0%` (MiniLM baseline) and `19.7%` (10k MiniLM) to `42.8%`, but at `1-in-20` (`5%`) positive prevalence expected precision is still `41–50%` (`0.4081` two-stage, `0.4514` MPNet single-stage, `0.5034 ± 0.0412` 10k MiniLM).
- **Antonyms & domain shift**: In the unbalanced 221k pool, antonyms are rare (`0.68%` of negatives) and account for over half of remaining false merges (`27/49` on `test`), while out-of-distribution `SimLex-999 (>= 6.0)` precision drops to `0.5300–0.5821`.
- **Auto-merge disabled by default**: `Jarvis(..., auto_merge=False)` keeps automatic entity merging off; use `propose_merges` (dry-run) and reversible `merge_nodes` / `unmerge` instead.

## Corpus Ingestion & Unlabelled Evaluation Pairs (`scripts/ingest_corpus.py`)

Run chunked, strict-LLM (`used_fallback = 0`), resumable ingestion and export unlabelled entity-pair candidates (requires `.env` LLM credentials):

```powershell
.\.venv\Scripts\python.exe -m scripts.ingest_corpus --plan
.\.venv\Scripts\python.exe -m scripts.ingest_corpus --full --model gemini-helium --prompt-mode flat --min-interval 15 --retry-503-wait 120
.\.venv\Scripts\python.exe -m scripts.ingest_corpus --export-pairs
```

- **Extraction model & coverage**: Built `data/corpus.db` (`3,768` nodes, `3,469` unique edges, `0` contradictions, `0` merges) using **`gemini-helium`** (`strict=True`, `auto_merge=False`, `timeout=600s`, `--min-interval 15`, `finish_reason="stop"` across all `14` completed batches with `0` fallbacks; `gemini-4-hydrogen` was unavailable with repeated `HTTP 503`).
- **`Operating_system.txt` omitted**: Only `11` of the `12` corpus articles (`14 / 15` planned batches, `131 / 145` sub-chunks, `57,651` words) are included; **`Operating_system.txt` (`14` chunks, `5,873` words) is not included** because the `20 / 20` daily HTTP request quota on `gemini-helium` was reached after `5` `HTTP 503` retries and `1` A/B test call.
- **Lower batched triple density**: Grouping up to `50,000` prompt characters per single-article call yielded **`62.12` raw triples (`60.17` unique edges) per `1,000` words** overall (`Central_processing_unit.txt` batch 0 yielded `44.62` edges / `1,000` words), compared with **`142.05` unique edges / `1,000` words** in the small `~2.7k`-char single-chunk `Data_structure.txt` trial (`gemini-4-hydrogen`); on shorter articles like `Data_structure.txt` (`8,186` chars), `gemini-helium` remained dense at `154.90` raw triples / `1,000` words.
- **Unlabelled pair export (`data/pairs_to_label.csv`)**: Exports `200` candidate pairs (`150` high-similarity + `50` random, shuffled, `label` left blank, **no score columns**) using **off-the-shelf `sentence-transformers/all-MiniLM-L6-v2`** so no fine-tuned contender selects its own evaluation pairs, with verbatim source sentences (`node_a_sentence`, `node_b_sentence`) attached for each term.

### Real-Graph Hand-Labelled Evaluation (`results/corpus_eval_report.json`)

Evaluate hand-labelled `data/pairs_labelled.csv` (thresholds selected on the tuning half only using `min_precision=0.90` with `F0.5` fallback; test half evaluated once):

```powershell
.\.venv\Scripts\python.exe -m scripts.eval_corpus_pairs
```

Dataset counts: `200` total rows (**`48` `1`s**, **`152` `0`s**, **`0` blanks**), stratified (`seed=42`) into **`100` tuning** (`24` `1`s, `76` `0`s) and **`100` test** (`24` `1`s, `76` `0`s):

| Model / Pipeline | Tune Threshold(s) | Test Precision | Test Recall | Test F1 | Raw Test Counts (`TP / FP / FN / TN`) |
| --- | :---: | ---: | ---: | ---: | --- |
| `all-MiniLM-L6-v2` *(off-the-shelf ref)* | `0.99` | `0.0000` *(0/0)* | `0.0000` *(0/24)* | `0.0000` | `TP=0, FP=0, FN=24, TN=76` |
| `best_entity_merger` *(10k MiniLM)* | `0.98` | `0.5714` *(4/7)* | `0.1667` *(4/24)* | `0.2581` | `TP=4, FP=3, FN=20, TN=73` |
| `best_bi_encoder_full` *(221k MPNet)* | `0.91` *(F0.5)* | `0.4615` *(12/26)* | `0.5000` *(12/24)* | `0.4800` | `TP=12, FP=14, FN=12, TN=62` |
| Two-stage (`MPNet + CrossEncoder`) | `0.85 / 0.86` *(F0.5)* | `0.4333` *(13/30)* | `0.5417` *(13/24)* | `0.4815` | `TP=13, FP=17, FN=11, TN=59` |
| `best_cross_encoder` *(standalone)* | `0.98` *(F0.5)* | `0.4643` *(13/28)* | `0.5417` *(13/24)* | `0.5000` | `TP=13, FP=15, FN=11, TN=61` |

- **Small sample size**: Only `200` pairs total (`24` positives and `76` negatives in each split), so a single prediction changes precision or recall by several percentage points and confidence bounds are wide.
- **Candidate selection bias**: `150` of the `200` pairs were drawn from the highest-similarity tail scored by off-the-shelf `all-MiniLM-L6-v2` (plus `50` random pairs). That over-represents hard lexical near-misses (modifier/temporal/version differences such as `1990s` vs `late 1990s` or `parity bit` vs `parity bit 2`) compared with random graph pairs, and means the off-the-shelf MiniLM baseline's own scores are directly coupled to candidate selection.
- **No model is safe for auto-merge**: On real graph pairs, maximum test precision across all evaluated models was `0.5714` (`4/7`) and fell to `0.43–0.46` (`43–46%`) at higher recall (`0.50–0.54`), well below a safe merge threshold (`>= 0.90`). Always keep `auto_merge=False` and use dry-run `propose_merges` plus human review (`merge_nodes` / `unmerge`).

## 3D Knowledge Graph Viewer (`graph_viewer/`)

Export any JARVIS SQLite database (strictly read-only via `?mode=ro`) to `graph.json` (gitignored) and open the Three.js / `d3-force-3d` viewer over a localhost-only (`127.0.0.1`) server:

```powershell
.\.venv\Scripts\python.exe -m scripts.view_graph
```

- By default, this exports `data/corpus.db` to `graph.json`, serves `graph_viewer/index.html` and `/graph.json` only on `127.0.0.1`, and opens it in your browser. Press `Ctrl+C` to stop the server.
- To view a different database or output path: `.\.venv\Scripts\python.exe -m scripts.view_graph path/to/other.db -o graph.json` (use `--no-browser` to serve without auto-opening a tab).
- When served over `http://127.0.0.1:<port>/`, `index.html` automatically fetches `graph.json` and calls `window.loadGraph(data)`; drag-and-drop and the file picker remain active if you want to load another JSON file manually (or add `?manual=1` / open `index.html` directly from `file://`). Internet access to `cdn.jsdelivr.net` is needed for Three.js and `d3-force-3d`.

## Stage 1: Design B Entity-Merge Judge (`scripts/stage1_judge_merges.py`)

Design B filters all unordered node pairs locally (`best_bi_encoder_full` with `max_seq_length=32` at `>= 0.55`, then `best_cross_encoder` at `>= 0.65`) and sends surviving pairs with source sentences to `deepseek/deepseek-v4.1-flash` (`batch_size=10`, frozen ontologist prompt) in strict dry-run mode (`auto_merge=False`):

```powershell
.\.venv\Scripts\python.exe -m scripts.stage1_judge_merges --plan
.\.venv\Scripts\python.exe -m scripts.stage1_judge_merges --judge --stage1-threshold 0.55 --stage2-threshold 0.65 --batch-size 10 --max-spend-inr 50.0
.\.venv\Scripts\python.exe -m scripts.stage1_judge_merges --apply-csv data/stage1_merges_to_approve_completed.csv --work-db data/corpus_stage1_copy.db --backup-db data/corpus_stage1_copy.backup.db
```

- **Judge dry-run results (`results/stage1_proposals_report.json`)**: Out of `7,097,028` node pairs in a copy of `data/corpus.db`, `10,084` passed `MPNet >= 0.55` and `4,110` passed `CrossEncoder >= 0.65`. Judging all `4,110` candidates cost `₹42.77` total (`₹1.05` 10-batch trial + `₹41.72` 401-batch completion; `621,442` prompt / `196,625` completion tokens in the 401-batch run), yielding **`236` proposed merges** (`3,874` rejected) with `0` merges applied during judging.
- **Review provenance limitation**: The `236` proposed merges in `data/stage1_merges_to_approve_completed.csv` (`183` `approve`, `53` `reject`, `0` blanks) were **decided by an AI assistant (`Claude`), not hand-reviewed by the user**.
- **Applied copy-DB snapshot & reversibility (`results/stage1_applied_report.json`)**: `data/corpus.db` was left untouched (`df48f0...`), `data/corpus_stage1_copy.db` was backed up to `data/corpus_stage1_copy.backup.db`, and **`165` non-overlapping approved merges** were applied (`18` overlapping approved pairs skipped because an earlier approved merge already collapsed an endpoint; `11` self-loops dropped, `0` conflicts):
  - **Before**: `3,768` nodes, `3,469` edges, `578` connected components
  - **After (`data/corpus_stage1_copy.db`)**: **`3,603` nodes** (`-165`), **`3,449` edges** (`-20`), **`502` connected components** (`-76`)
  - **Verified reversible**: Single-merge `unmerge(merge_id)` and full reverse-order `unmerge("all")` after SQLite reload on a temporary verification copy restored the exact original counts (`3,768` nodes, `3,469` edges, `578` connected components, `0` active merges). `auto_merge` remains `False` by default.

## Stage 1.5: Symbolic Reasoning Engine v0.1 (`jarvis/reasoning/`, `scripts/stage1_5_reasoning.py`)

Symbolic forward chaining (`max_depth=3`, `confidence_decay=0.85`, `0` LLM calls during inference) evaluated on a schema-v3 copy (`data/corpus_stage1_reasoning.db`) of the Stage 1 merged graph (`data/corpus_stage1_copy.db`, leaving both `data/corpus.db` and `data/corpus_stage1_copy.db` untouched):

```powershell
.\.venv\Scripts\python.exe -m scripts.stage1_5_reasoning
.\.venv\Scripts\python.exe -m scripts.stage1_5_reasoning --finalize --false-indices 3,4,5,8,16,36,50
```

- **Approved mappings**: `IS_A` Recommended (`is_a`, `is_type_of`, `classified_as`, `type_of`, `is_subclass_of`, `is_form_of`), `PART_OF` approved subset (`part_of`, `is_part_of`, `component_of`, `is_core_part_of` — `critical_part_of` excluded), `HAS_PROPERTY` Recommended (typed `has_*` property predicates + `has`, preserving specific predicates on inherited facts), and `SYMMETRIC` Strict Core only (`equivalent_to`, `contrasts_with`, `interacts_with`, `distinct_from`, `alternative_to`, `synonymous_with`, `opposite_of`, `differs_from`, `connected_to`, `interconnected_with`); `"is"`, `is_example_of`, `example_of`, `includes`, and `related_to` remain unmapped.
- **Initial run counts (`0.0110s`)**: **`91` derived facts** (`87` at depth `1`, `4` at depth `2`; `0` overrides blocked, `0` conflicts): `is_a_transitivity = 45`, `part_of_transitivity = 2`, `has_property_inheritance = 21`, `symmetric = 23`.
- **50-fact sample acceptance (`results/stage1_5_reasoning_sample.json`, `results/stage1_5_acceptance_sample.md`)**: Included all `2` `PART_OF` and all `21` inherited `HAS_PROPERTY` facts plus `27` randomly sampled `IS_A`/`SYMMETRIC` facts (`seed=42`). Verdicts were **reviewed assisted by AI, not completely hand-checked** (`FALSE = 3, 4, 5, 8, 16, 36, 50`; all others `TRUE`):
  - **Overall**: **`43 / 50`** (`86.0%`)
  - **`is_a_transitivity`**: **`18 / 19`** (`94.7%`; `1` false: `#36`)
  - **`part_of_transitivity`**: **`2 / 2`** (`100.0%`)
  - **`has_property_inheritance`**: **`16 / 21`** (`76.2%`; `5` false: `#3, #4, #5, #8, #16`)
  - **`symmetric`**: **`7 / 8`** (`87.5%`; `1` false: `#50`)
- **Observed limitations**:
  - **Quantifiers flattened during extraction**: Phrases like `"many/some X"` were extracted as unqualified `"X"` assertions, causing over-broad inheritance (e.g. `"many high-level languages have built-in data structure support"` inheriting to `Superplan`, `#16`).
  - **Upstream false premise**: The stored wrong premise `"non-volatile memory is_a semiconductor memory"` corrupted downstream conclusions (affecting sample items **`29–31, 36, 39, 41`**). Removing that single stored edge on the reasoning copy `data/corpus_stage1_reasoning.db` only (without tuning rules) immediately invalidated `8` derived facts (`eeprom`, `eprom`, `flash memory`, `magnetic-core memory`, `optical disc`, `prom`, `read-only memory`, `rom` `is_a semiconductor memory`) and recomputed to **`83` derived facts** in `0.0107s` (`is_a_transitivity = 37`, `part_of_transitivity = 2`, `has_property_inheritance = 21`, `symmetric = 23`).
  - **Superscripts flattened by `fetch_corpus.py`**: Wikipedia superscripts were stripped/flattened (e.g. $2^r - 1 \to$ `2r - 1`, $2^r - r - 1 \to$ `2r - r - 1`), affecting inherited Hamming-code formulas (`#4, #5, #8`).

## Stage 3: End-to-End QA Benchmark (`scripts/stage3_benchmark.py`)

Evaluates six systems under identical prompts allowing `"Unanswerable"`, isolated DB copies (`reinforce=False`), `1` stateless API call per `(system, question)` on `deepseek/deepseek-v4.1-flash`, a shared `850`-subword context limit (`all-mpnet-base-v2` tokenizer) across all retrieved modes `(a)–(e)`, retrieval/split tuning strictly on `dev` (`30` questions), one frozen `test` run (`69` questions: `35 single_fact`, `24 multi_hop`, `10 unanswerable`; `q088` excluded from `v2`), and shuffled blind `G2` grading (`batch_size=15`, no system labels or contexts shown to the grader).

- **Dev tuning (`results/stage3_dev_retrieval_tuning.json`, `results/stage3_dev_report.json`)**: Plain vector uses `all-MiniLM-L6-v2` over `914` single-newline paragraphs (`84.0%` dev hit rate); JARVIS uses `hub_balanced` BFS (`deep_d3_n30_e60`, `72.0%` dev hit rate across `(b)–(d)` vs `52–56%` with unguarded stock BFS); hybrid `(e)` uses `vector_fraction = 0.40` (`340` vector cap + remaining tokens for `(d)` facts, `80.0%` dev hit rate). On `dev` (`n=30`), overall blind-graded accuracy was: `(0)` `53.3%`, `(a)` `86.7%`, `(b)` `70.0%`, `(c)` `70.0%`, `(d)` `66.7%`, `(e)` `76.7%`.

### Frozen `test` Results (`n = 69`, `results/stage3_test_report.json`)

| System | Overall Acc (`95%` Wilson CI) | `single_fact` (`n=35`) | `multi_hop` (`n=24`) | `unanswerable` (`n=10`) | Retrieval Hit (2-Hop) | Mean Ctx Tok | Exact McNemar `p` vs `(a)` (`Δ Acc`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `(0)` No retrieval *(closed-book)* | `60.87%` *(42/69)* `[49.07%, 71.52%]` | `85.71%` *(30/35)* | `50.00%` *(12/24)* | `0.00%` *(0/10)* | `0.00%` *(0/59)* | `0.00` | **`0.043285`** (`-15.94pp`) |
| `(a)` Plain vector search | `76.81%` *(53/69)* `[65.60%, 85.19%]` | `100.00%` *(35/35)* | `33.33%` *(8/24)* | `100.00%` *(10/10)* | `83.05%` *(49/59; `62.50%`)* | `785.96` | *baseline* |
| `(b)` JARVIS without merges | `57.97%` *(40/69)* `[46.21%, 68.89%]` | `71.43%` *(25/35)* | `20.83%` *(5/24)* | `100.00%` *(10/10)* | `61.02%` *(36/59; `8.33%`)* | `752.43` | **`0.002350`** (`-18.84pp`) |
| `(c)` JARVIS with merges | `63.77%` *(44/69)* `[51.98%, 74.10%]` | `77.14%` *(27/35)* | `29.17%` *(7/24)* | `100.00%` *(10/10)* | `66.10%` *(39/59; `20.83%`)* | `772.25` | **`0.049042`** (`-13.04pp`) |
| `(d)` JARVIS merges + reasoning | `62.32%` *(43/69)* `[50.52%, 72.82%]` | `74.29%` *(26/35)* | `29.17%` *(7/24)* | `100.00%` *(10/10)* | `66.10%` *(39/59; `16.67%`)* | `772.64` | **`0.030884`** (`-14.49pp`) |
| `(e)` Hybrid (`0.40` vec + `(d)`) | `79.71%` *(55/69)* `[68.78%, 87.51%]` | `100.00%` *(35/35)* | `41.67%` *(10/24)* | `100.00%` *(10/10)* | `81.36%` *(48/59; `50.00%`)* | `811.13` | `0.753906` (`+2.90pp`, n.s.) |

- **Conclusion**: **Graph-only retrieval (`(b)–(d)`, `57.97%–63.77%`) was significantly worse than plain vector search (`(a)`, `76.81%`, exact McNemar `p = 0.002350–0.049042`), driven by missing details on `single_fact` (`71.43%–77.14%` vs `100.00%`, `p <= 0.007812`, yielding `25–29` `false_unanswerable` abstentions and `0` wrong answers). The hybrid `(e)` improvement of `+2.90pp` (`79.71%` vs `76.81%`; `6` hybrid-only wins vs `4` vector-only wins, all on `multi_hop`) was not statistically significant (`p = 0.753906`).**
- **Hallucination control & spend**: Grounded retrieval eliminated closed-book unanswerable hallucinations (`10/10` across `(a)–(e)` vs `0/10` for `(0)`, `p = 0.001953`). Total settled Stage 3 AICredits spend across all `634` HTTP calls (`594` `dev`+`test` answers and `40` blind grading batches) was **`₹15.08`** (`₹4.73` trial/`dev` + `₹10.35` `test`), well under the `₹45.00` cap.

## Experimental `v1.1` Phase 1 (`v1.1-phase1-semantic`, unmerged)

An unmerged experimental branch (`v1.1-phase1-semantic`) adds toggleable local embedding seeds, similarity + distance fact ranking, and inline deduplicated source sentences within the `850`-token budget. On the `dev` split (`n = 30`, blind `G2` grading on `deepseek/deepseek-v4.1-flash`), semantic retrieval scored **`22/30`** (`73.33%`; `15/15` `single_fact`, `2/10` `multi_hop`, `5/5` `unanswerable`) against **`20/30`** (`66.67%`) for the `hub_balanced` baseline (**`p = 0.69`**, two-sided exact McNemar `p = 0.6875`, not significant) and **`26/30`** (`86.67%`) for plain vector search; **`multi_hop` accuracy was unchanged** (`2/10` vs `2/10`).

## Release Limitations (`v1.0.0`)

- **Small AI-written and AI-reviewed benchmark, not hand-checked**: The `99` frozen Stage 3 questions (`30` `dev`, `69` `test`) were drafted from the corpus text and reviewed/revised via AI-assisted passes (`Claude`), not hand-checked by the author.
- **AI-reviewed merges and reasoning sample**: Stage 1 merge approvals (`165` applied merges from `236` proposals) were decided by an AI assistant (`Claude`), and the Stage 1.5 `50`-fact reasoning evaluation was reviewed assisted by AI rather than completely hand-checked. Auto-merging (`auto_merge=False`) stays **off** by default.
- **Wikipedia facts the model may already know**: Pretraining overlap allows closed-book answering (`(0)` scored `60.87%` overall and `50.00%` on `multi_hop` on `test`) even when zero retrieved context is supplied.
- **Small `11`-article corpus**: Only `11` English Wikipedia CS articles were ingested (`Operating_system.txt` omitted due to extraction quota), and batched `gemini-helium` triple extraction had lower density (`60.17` unique edges/`1,000` words overall) and upstream extraction errors (`many/some` flattened; `non-volatile memory is_a semiconductor memory` manually removed on the reasoning copy).
- **Flattened formulas**: Wikipedia HTML superscripts and mathematical formatting are flattened by `fetch_corpus.py` (`2r - 1` instead of $2^r - 1$), limiting exact quantitative/formula extraction.
- **Single answer & grader model**: All Stage 3 experiments used one model (`deepseek/deepseek-v4.1-flash` via AICredits) for both answering and anonymized blind `G2` grading.

## Development & AI Assistance

- The code was built with **Antigravity** and reviewed with **Claude**.
- Models used across pipelines: local `sentence-transformers/all-MiniLM-L6-v2`, `sentence-transformers/all-mpnet-base-v2`, and `cross-encoder/ms-marco-MiniLM-L-6-v2` (retrieval & Stage 1/2 entity resolution); `gemini-helium` (corpus triple extraction); and `deepseek/deepseek-v4.1-flash` via AICredits (Stage 1 merge judge, Stage 3 answering, and Stage 3 blind `G2` grading).
