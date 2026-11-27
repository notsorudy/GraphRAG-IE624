# GraphRAG — Graph-Based Retrieval-Augmented Generation

**IE-624 Generative and Agentic AI, IIT Bombay**
Akshat Sharma (23B0311) · Rudraksh Sharma (23B2496) · Guide: Prof. Manjesh Kumar

We built GraphRAG from scratch in plain Python. It is a multi-hop question-answering system:

- **Indexing:** an LLM turns paragraphs into a knowledge graph, and guarded entity resolution merges duplicate names.
- **Answering:** a 2-hop walk from the question's entities picks the paragraphs to show the LLM.

We compared it with **vector RAG** and with the **LLM alone**, using the same model and the same 10 passages of context, on three multi-hop benchmarks.

Final report: [`report/main.pdf`](report/main.pdf).

## Headline results

| Benchmark | System | EM | F1 | All gold paragraphs retrieved |
|---|---|---|---|---|
| **2WikiMultiHopQA** (100 q) | LLM alone | 0.39 | 0.49 | — |
| | Vector RAG | 0.64 | 0.71 | 0.66 |
| | **GraphRAG** | **0.77** | **0.83** | **0.99** |
| MuSiQue dev (20 q) | LLM alone | 0.30 | 0.33 | — |
| | Vector RAG | 0.50 | 0.55 | 0.30 |
| | **GraphRAG** | **0.55** | **0.62** | **0.45** |
| HotpotQA dev (20 q) | LLM alone | 0.30 | 0.47 | — |
| | Vector RAG | 0.55 | 0.76 | 1.00 |
| | GraphRAG | 0.55 | 0.74 | 1.00 |

- **2Wiki:** GraphRAG beats vector RAG by 13 EM points. It is right where vector RAG is wrong on 16 questions, and the reverse happens on 3: McNemar exact test, **p = 0.004**.
- **2Wiki bridge-comparison questions:** vector RAG finds all gold paragraphs in its top 5 for **4%** of questions; the graph does for **72%**.
- **Accuracy by 2Wiki type** (vector → GraphRAG):

  | Type | Vector RAG | GraphRAG |
  |---|---|---|
  | bridge-comparison | 0.72 | **0.92** |
  | inference | 0.64 | **0.88** |
  | compositional | 0.48 | **0.64** |
  | comparison | **0.96** | 0.92 |

---

## 1. Reproduce the results without any API key (≈10 minutes)

The repository ships everything needed to re-score and replay our runs:

- **Processed data:** sampled questions, corpora, chunks and LLM extractions in `data/processed/`.
- **Graphs:** in `outputs/graphs/`.
- **Outputs:** all retrieval and QA outputs in `outputs/`.
- **Replay cache:** `cache/replay_cache.sqlite` (188 KB, read-only). It holds every question-entity and answer LLM response we used.

### Setup

Use Python 3.11. Commands for **Windows (PowerShell)**:
```powershell
git clone https://github.com/notsorudy/GraphRAG-IE624.git
cd GraphRAG-IE624
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```
**Linux / macOS:** run the same commands, but activate with `source .venv/bin/activate`.

**Note:** `requirements.txt` pins older versions of some packages (pandas, pydantic, pyarrow, and others). Windows Smart App Control blocks the DLLs of very new releases, and these versions are known to load. On other machines, newer versions also work.

### Commands

```bash
# 1. Replay every saved answer (3 systems x 3 benchmarks = 420) with no API keys.
#    Expected output: "ALL OK"
python -X utf8 scripts/check_replay.py

# 2. Retrieval tables (Recall@k / All@k for vector, 2-hop, PPR, hybrid). No LLM calls.
python -X utf8 scripts/eval_retrieval.py twowiki
python -X utf8 scripts/eval_retrieval.py musique_dev
python -X utf8 scripts/eval_retrieval.py hotpotqa_dev

# 3. Answer tables (EM / F1 / Acc / citation precision) from the saved answers. No LLM calls.
python -X utf8 scripts/rescore_qa.py twowiki
python -X utf8 scripts/rescore_qa.py musique_dev
python -X utf8 scripts/rescore_qa.py hotpotqa_dev

# 4. Unit tests
python tests/test_chunking.py
python tests/test_triple_eval.py
python tests/test_resolution.py
```

- **First run:** downloads the BGE-base embedding model (≈440 MB) from Hugging Face, then embeds the chunks and entity names on CPU (≈3 minutes). It does not need an API key.
- **Why `-X utf8`:** it keeps accented names (e.g. *Muž, který stoupl v ceně*) printable on Windows consoles.
- **How the replay works:** the LLM client looks up every request in the replay cache before calling any API (`llm.replay_cache_path` in `config.yaml`). With temperature 0 and sorted graph iteration, every prompt is rebuilt byte-for-byte, so it hits the cache.

### Demo (optional)

```bash
python -m streamlit run app.py
```
- Opens at http://localhost:8501. On Windows, use `python -m streamlit`, not `streamlit.exe`.
- It shows LLM alone, vector RAG and GraphRAG side by side, with the retrieved passages and an interactive graph neighbourhood.
- Benchmark questions replay from the cache; questions you type yourself need API keys.

---

## 2. Rebuild everything from scratch (needs free API keys)

1. Copy `.env.example` to `.env` and add free keys from:
   - [Groq](https://console.groq.com)
   - [Cerebras](https://cloud.cerebras.ai)
   - [Google AI Studio](https://aistudio.google.com) (Gemini)
2. Run `python scripts/check_providers.py` to check that each provider answers.

Then run the pipeline in this order. Every step is resumable: LLM calls are cached in `cache/llm_cache.sqlite`, so a quota stop costs nothing, and you simply re-run the step the next day.

| # | Command | What it does | LLM? |
|---|---|---|---|
| 1 | `python -X utf8 scripts/download_data.py` | Fetches HotpotQA / 2Wiki / MuSiQue validation pages (HF datasets-server API) + arXiv abstracts into `data/raw/`; stratified 100-question samples (seed 42) + pooled corpora | no |
| 2 | `python -X utf8 scripts/chunk_corpus.py` | 1 paragraph = 1 chunk, title prepended, ≤512 tokens → `chunks.jsonl` | no |
| 3 | `python -X utf8 scripts/make_subsets.py` | 20-question dev corpora (`musique_dev`, `hotpotqa_dev`, `arxiv100`) | no |
| 4 | `python -X utf8 scripts/extract_corpus.py twowiki musique_dev hotpotqa_dev` | LLM entity/relation/attribute extraction, 4 chunks per call → `extractions.jsonl` | yes (~1.5k tokens/chunk) |
| 5 | `python -X utf8 scripts/build_graph.py twowiki --ablation` | Entity resolution + NetworkX graph → `outputs/graphs/<corpus>.json` (run per corpus) | no |
| 6 | `python -X utf8 scripts/eval_retrieval.py twowiki` | Retrieval metrics for 4 retrievers (run per corpus) | question entities only |
| 7 | `python -X utf8 scripts/run_qa.py twowiki` | Answers for `none`, `vector`, `khop` → `outputs/qa/` (run per corpus) | yes |
| 8 | `python -X utf8 scripts/rescore_qa.py twowiki` | Re-scores saved answers | no |
| 9 | `python -X utf8 scripts/export_replay_cache.py` | Writes the shippable replay cache | no |

Optional analyses:
- `scripts/extraction_experiment.py`: the prompt and batch-size experiment in `outputs/step4/`.
- `scripts/graph_coverage.py`: are the gold reasoning paths present in the graph?
- `scripts/inspect_data.py twowiki`: sample questions and their gold paragraphs.

**Cost and time:** 2Wiki indexing is on the order of 1M tokens (~1.5k per paragraph), which takes about 1–2 days of free quota. Answering is ≈0.5M tokens for 3 systems × 100 questions.

---

## 3. How it works

```
Indexing   paragraphs → chunking → LLM extraction → entity resolution → knowledge graph + BGE embeddings
Answering  question → question entities (LLM) → link to nodes → 2-hop walk → top-10 chunks + graph facts → LLM answer + citations
```

| Stage | Choice | Why |
|---|---|---|
| LLM | `gpt-oss-120b`, temperature 0, `reasoning_effort: low`. Groq and Cerebras serve the **same** model, so a fallback never changes the model | Free; valid JSON and no dangling relations in a head-to-head test |
| Question entities | Gemini 3.1 Flash-Lite (fallback: gpt-oss on Groq) | Separate quota from extraction |
| Embeddings | Local `BAAI/bge-base-en-v1.5` (768-dim, CPU) | Gemini's free embedding tier capped at ~1k texts/day |
| Data | 100 questions per benchmark, stratified by type, seed 42; 20-question dev subsets. Gold + distractor paragraphs pooled into one corpus | Retrieval must find 2–4 gold paragraphs among hundreds |
| Chunking | 1 paragraph = 1 chunk, title prepended, ≤512 tokens, 1-sentence overlap when split | 42–63% of paragraphs refer to their subject only by pronoun |
| Extraction | 10 entity types + OTHER; relation = snake_case label + description; dates and nationality as **attributes**, not nodes; aliases. Prompt v2, 4 chunks per call, no gleaning | 94% gold-triple recall at 1.5k tokens/chunk (see table below) |
| Resolution | Union-find: exact name → alias → BGE cosine ≥ 0.82, **guarded** and complete-link | Naive embedding merges fused the 1st–11th Earls of Shaftesbury |
| Graph | NetworkX MultiDiGraph: entity nodes, chunk nodes (`mentioned_in`), relation edges | Walks end on citable paragraphs (HippoRAG style) |
| Linking | Exact name/alias match, plus the top-2 nodes with cosine ≥ 0.80 | |
| Retrieval | **2-hop expansion**: score halves per hop; a chunk's score is the sum of the scores of its entities. Also tested: vector, Personalized PageRank (α = 0.5), and hybrid RRF (k = 60) | Best All@10 on 2Wiki (0.99) |
| Generation | 10 chunks for every system; GraphRAG also gets ≤ 40 graph-fact lines; JSON answer + citations | Controlled comparison |
| Metrics | SQuAD EM/F1 with accent folding + date equivalence; Acc = gold contained in the answer; All@k; citation precision; McNemar | |

The **guard** for embedding merges requires all of the following:
- identical numbers, ordinals and Roman numerals;
- a shorter name of at least 2 words;
- every word of the shorter name present in the longer one;
- at most 2 extra words for people and 1 for anything else;
- agreement across **all** name pairs of the two clusters (complete link).

**Determinism:** Python randomises set iteration order per process. All graph iteration is therefore sorted, so prompts are identical across runs; we checked this under `PYTHONHASHSEED` 1 and 12345.

### Extraction experiment (2Wiki dev gold paragraphs: 53 chunks, 50 gold triples)

| Prompt · chunks/call | Gold-triple recall | Tokens/chunk | Bad JSON |
|---|---|---|---|
| v1 · 1 | 86% | 2,191 | 0 |
| v1 · 4 | 88% | 1,455 | 0 |
| v1 · 4 + gleaning | 94% | 3,076 | 0 |
| **v2 · 4 (used)** | **94%** | **1,496** | 0 |
| v2 · 8 | 68% | 1,175 | 2 |

### 2Wiki graph
- **Size:** 3,820 entities and 3,651 relation edges.
- **Merges:** 627 exact, 21 alias, 91 embedding.
- **Gold coverage:** 90% of gold triples are present, and 80 of 100 questions have their complete gold path in the graph.

### Retrieval: all gold paragraphs in the top 10

| Corpus | Vector | 2-hop | PPR | Hybrid |
|---|---|---|---|---|
| 2Wiki (100 q, 837 paragraphs) | 0.66 | **0.99** | 0.97 | 0.87 |
| MuSiQue dev (20 q, 381) | 0.30 | 0.45 | 0.50 | **0.55** |
| HotpotQA dev (20 q, 200) | 1.00 | 1.00 | 1.00 | 1.00 |

Full tables (R@2/5/10, All@2/5/10, by type) are in `outputs/retrieval/*_summary.json`. Per-question answers are in `outputs/qa/*.jsonl`.

---

## 4. Repository layout

```
config.yaml              every setting (providers, roles + fallbacks, data, chunking, extraction, retrieval, generation)
src/graphrag/
  llm.py                 call(role, messages): cache + replay cache + retry/backoff + same-model fallback + provenance
  embeddings.py          local BGE (or Gemini) embeddings with a SQLite cache
  chunking.py            sentence splitter + document-aware chunking
  extraction.py          extraction prompt, tolerant JSON parsing, batching
  graph.py               entity resolution (union-find + guard) and graph building
  retrieval.py           entity linking + vector / k-hop / PPR / hybrid retrievers
  generation.py          prompts (passages + graph facts) and answer parsing
  qa_metrics.py          EM / F1 / Acc with accent folding and date equivalence
  triple_eval.py         gold-triple matching for the extraction experiment
scripts/                 runnable pipeline steps (see section 2) + check_replay.py
tests/                   unit tests (chunking, triple matching, resolution guard)
data/processed/          sampled questions, corpora, chunks, extractions
outputs/                 graphs, retrieval + QA results, extraction experiment
cache/replay_cache.sqlite  LLM responses needed to replay all reported answers
app.py                   Streamlit demo
report/                  final report (LaTeX source + PDF)
presentation/            slide prompts / deck sources
docs/                    study guide
```

The repository leaves out `.env` (API keys), the full LLM cache, the embedding cache and `data/raw/`; all of them are re-created by the scripts.

## 5. Data and licences

| Dataset | Source | Licence |
|---|---|---|
| HotpotQA (Yang et al., 2018) | `hotpotqa/hotpot_qa` (distractor, validation) | CC BY-SA 4.0 |
| 2WikiMultiHopQA (Ho et al., 2020) | `framolfese/2WikiMultihopQA` (validation) | Apache 2.0 |
| MuSiQue (Trivedi et al., 2022) | `dgslibisey/MuSiQue` (validation) | CC BY 4.0 |
| arXiv abstracts (demo corpus) | arXiv API | arXiv metadata (CC0) |

`data/processed/` holds small derived subsets of these datasets, redistributed under their original licences, with credit to the original authors.

## 6. Limitations

- MuSiQue and HotpotQA were evaluated on 20 questions each (free-quota limit), so one question = 5 points.
- The model sometimes answers "unknown" even when the evidence is present (2Wiki: 5 times for GraphRAG, 10 for vector RAG).
- Long chains break when one graph link is missing (10% of gold triples were not extracted).
- No community summaries, so there is no support for global, theme-level questions.
