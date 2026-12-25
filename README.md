# JARVIS

JARVIS is a persistent, typed, weighted knowledge graph memory and sparse subgraph retrieval engine designed to run alongside an LLM.

## What JARVIS Does

- **Graph Model (`jarvis/models.py`, `jarvis/graph.py`)**: Concepts are normalized nodes (with alias tracking) connected by directed, typed, weighted edges.
- **Extraction (`jarvis/llm.py`, `jarvis/extractor.py`)**: Extracts structured `Triple` assertions via an LLM client with automatic deterministic regex fallback (including negation).
- **Sparse Subgraph BFS Querying (`jarvis/query.py`)**: Activates query seed concepts and runs bounded, weight-prioritized breadth-first traversal to retrieve a compact grounded context.
- **Dynamic Memory Lifecycle (`jarvis/graph.py`)**: Supports asymptotic reinforcement on repeated assertions/queries, UTC elapsed-time and step-based decay/pruning, and configurable contradiction resolution (explicit negation, antonym relations, exclusive/functional relations).
- **SQLite Persistence (`jarvis/storage.py`)**: Transactional SQLite backend (`schema_version = 2`) with incremental dirty-row saves, UTC ISO-8601 timestamps, atomic rollback, secret stripping, and persistent reversible merge history.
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

## Running Tests and Phase 2 Scripts

Run the unit test suite:

```powershell
.\.venv\Scripts\pytest.exe -v
```

Build the word-disjoint WordNet + SimLex-999 splits and run the `all-MiniLM-L6-v2` baseline:

```powershell
.\.venv\Scripts\python.exe -m scripts.phase2_baseline
```

Run validation-only tuning, 3-seed fine-tuning (`42, 43, 44`), and one-time held-out evaluation:

```powershell
.\.venv\Scripts\python.exe -m scripts.phase2_finetune
```

## Phase 2 Results (`all-MiniLM-L6-v2`, `val` precision floor `>= 0.90`)

Dataset: `10,000` train (`4,000` synonyms, `6,000` hard negatives), `2,500` val, `2,500` test (word-token disjoint, `seed=42`, SimLex-999 excluded from `train`/`val`). Hyperparameters (`CosineSimilarityLoss`, `4` epochs) and decision thresholds were chosen strictly on `val`. Tracked JSON artifacts live in `results/`.

| Benchmark & Model | Threshold | Precision | Recall | F1 | P @ 1-in-20 (`5%`) | False Merges (ant / hyp / sib) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **WordNet `test` — Baseline** (`all-MiniLM-L6-v2`) | `0.85` | `0.9091` | `0.0800` | `0.1471` | `0.4412` | `8` (`1` / `5` / `2`) |
| **WordNet `test` — Fine-tuned** (3-seed mean ± std) | `0.833 ± 0.005` | `0.9270 ± 0.0113` | `0.1970 ± 0.0086` | `0.3248 ± 0.0110` | `0.5034 ± 0.0412` | `12–20` (`0` ant, `7–11` hyp, `5–9` sib) |
| **SimLex-999 (`>= 6.0`) — Baseline** ($\rho = 0.4462$) | `0.85` | `0.8333` | `0.0154` | `0.0303` | `0.3541` | `1` |
| **SimLex-999 (`>= 6.0`) — Fine-tuned** ($\rho = 0.4002 \pm 0.0066$) | `0.833 ± 0.005` | `0.8878 ± 0.0185` | `0.0720 ± 0.0096` | `0.1330 ± 0.0164` | `0.4680 ± 0.0444` | `2–4` |

## Current Limitations

- **Low recall under high-precision gating**: At a `>= 0.90` validation precision floor, the fine-tuned bi-encoder reaches `19.7%` recall (`0.1970 ± 0.0086`) on WordNet `test` and `7.2%` on `SimLex-999 (>= 6.0)`.
- **Base-rate precision drop on sparse graphs**: When only 1 in 20 (`5%`) candidate node pairs is a true synonym, expected precision is roughly `50%` (`0.5034 ± 0.0412`), making automatic merging unsafe without stronger verification.
- **Auto-merge disabled by default**: `Jarvis(..., auto_merge=False)` keeps automatic entity merging off; use `propose_merges` (dry-run) and reversible `merge_nodes` / `unmerge` instead.
