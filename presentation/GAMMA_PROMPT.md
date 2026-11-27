# Gamma input — GraphRAG final presentation

HOW TO USE: In Gamma choose **Create → Paste in text**. Copy PART 1 into the prompt / "additional instructions" box. Copy PART 2 (the slide outline) as the main text.
Settings:
- **Presentation**, 16:9
- "Preserve this exact text" / "Text content: keep", if offered
- ~15 cards
- Theme: clean light academic (navy + orange accent)

All numbers below are the FINAL, reproducible results. Do not change them.

---------------------------------------------------------------------
## PART 1 — Instructions for Gamma (paste into the prompt box)

Create a 15-slide final project presentation for a university course (IE-624 Generative and Agentic AI, IIT Bombay). The audience is a professor and classmates who know machine learning basics.

Style:
- Clean, academic and minimal.
- Navy text on an off-white background, one orange accent colour for "GraphRAG / our method" and blue for "vector RAG / baseline".
- No stock photos of people or robots. Use diagrams, simple icons, tables and bar charts instead.

Content rules:
- Keep every number exactly as given. Turn the tables into real tables or bar charts.
- One main idea per slide; short bullet points (max ~6 per slide); titles as short phrases.
- Put the longer explanations in the speaker notes, not on the slide.
- Slide 9 is a big "headline number" statement slide.

---------------------------------------------------------------------
## PART 2 — Slide-by-slide content (paste as the main text)

### Slide 1 — Title
GraphRAG: Graph-Based Retrieval-Augmented Generation
Multi-hop question answering over a knowledge graph built automatically from text
IE-624 Generative and Agentic AI · IIT Bombay
Akshat Sharma 23B0311 · Rudraksh Sharma 23B2496
Under the guidance of Prof. Manjesh Kumar
Speaker notes: We built a GraphRAG system end to end: an LLM turns documents into a knowledge graph, and questions are answered by walking that graph to the right paragraphs. We compare it with standard vector RAG and with the LLM alone on three multi-hop benchmarks.

### Slide 2 — The problem: multi-hop questions
- LLMs hallucinate and lack niche facts → RAG retrieves supporting paragraphs first.
- Standard (vector) RAG retrieves paragraphs that look similar to the question.
- Multi-hop questions chain facts across documents through "bridge" entities the question never names.
- Example: "Which film has the director born first, Muž, který stoupl v ceně or Valdez Is Coming?"
  - Hop 1: the film paragraphs name the directors (Zdeněk Podskalský, Edwin Sherin).
  - Hop 2: the directors' own paragraphs give their birth years (1923, 1930).
- Vector RAG found only the 2 film paragraphs, not the 2 director paragraphs.
- On 2Wiki bridge-comparison questions, vector RAG retrieved all needed paragraphs for only 4% of questions (top 5).
Visual: a small chain diagram: Question → Film → (directed by) → Director → (born) → Year.

### Slide 3 — Our approach: GraphRAG pipeline
Indexing (once per corpus):
Paragraphs → Chunking (1 paragraph per chunk, title added) → LLM extraction (entities, relations, dates, aliases) → Entity resolution (merge duplicates) → Knowledge graph (entity + paragraph nodes) + BGE embeddings

Answering (per question):
Question → find its entities (LLM) → link to graph nodes → 2-hop graph walk → rank paragraphs → 10 paragraphs + graph facts → LLM answer with citations
Visual: two-row flowchart; highlight "2-hop graph walk" and "LLM answer" in orange.
Speaker notes: Indexing runs once. At question time we start from the question's entities, walk two hops along relations, and collect the paragraphs those entities came from. The LLM also gets a short list of graph facts such as birth dates.

### Slide 4 — Setup: data, model, tools
| Benchmark | Questions | Paragraphs | What it tests |
|---|---|---|---|
| 2WikiMultiHopQA | 100 | 837 | entity chains & comparisons |
| MuSiQue (dev) | 20 | 381 | 2–4 hop chains, shortcut-resistant |
| HotpotQA (dev) | 20 | 200 | 2-hop, often answerable by similarity |
- Questions sampled per type (stratified, seed 42). Each question's gold + distractor paragraphs are pooled into one shared corpus.
- LLM: gpt-oss-120b (free tiers of Groq + Cerebras; the same model on both). Embeddings: BGE-base (local).
- Built in plain Python + NetworkX (no LangChain), so every step is visible and testable.
- The free quota (~1.2M tokens/day) set the scale: 2Wiki at full scale, the others as 20-question dev sets.

### Slide 5 — Building the graph: extraction (measured, not guessed)
- The LLM reads 4 paragraphs per call and returns JSON entities + relations.
- 10 entity types + OTHER; relations = short label + one-line description.
- Dates and nationality stored as attributes, not nodes (avoids "1942" hub nodes).
- Each entity also lists its aliases.
Experiment vs 2Wiki gold facts (53 paragraphs, 50 gold triples):
| Setting | Gold facts found | Tokens / paragraph |
|---|---|---|
| Prompt v1, 1 per call | 86% | 2,191 |
| Prompt v1, 4 per call | 88% | 1,455 |
| v1 + "gleaning" 2nd pass | 94% | 3,076 |
| **Prompt v2, 4 per call (chosen)** | **94%** | **1,496** |
| Prompt v2, 8 per call | 68% | 1,175 |
Key point: a better prompt matched a second LLM pass at half the cost.

### Slide 6 — Entity resolution: merging names without fusing families
- Different mentions of the same entity must become one node, or multi-hop chains break.
- Naive embedding-similarity merging fused the 1st–11th Earls of Shaftesbury, the de Clare sisters, and Henry II with Edward II.
- Our guarded merge requires same type, cosine ≥ 0.82, identical numbers/ordinals, all words of the shorter name inside the longer, and agreement across whole clusters.
- The resulting 2Wiki graph:
  - 3,820 entities and 3,651 relations
  - 90% of gold facts present
  - 80 of 100 questions have their full reasoning path in the graph
Visual: before/after mini graph (one merged "Earl" blob vs separate Earls).

### Slide 7 — Four retrievers compared
- Vector (baseline): most similar paragraphs to the question.
- **2-hop expansion (ours)**: link the question's entities to nodes, walk 2 hops (score halves per hop), rank paragraphs by the entities they mention.
- Personalized PageRank (the HippoRAG method): a random walk restarting at the question's entities.
- Hybrid: reciprocal rank fusion of vector + PageRank.
- Metric: "all gold paragraphs in top k". A multi-hop question is only answerable if every needed paragraph is retrieved. It needs no LLM to compute.

### Slide 8 — Retrieval results
All gold paragraphs in the top 10:
| Benchmark | Vector | 2-hop | PageRank | Hybrid |
|---|---|---|---|---|
| 2WikiMultiHopQA | 0.66 | **0.99** | 0.97 | 0.87 |
| MuSiQue (dev) | 0.30 | 0.45 | 0.50 | 0.55 |
| HotpotQA (dev) | 1.00 | 1.00 | 1.00 | 1.00 |
- 2Wiki bridge-comparison (top 5): vector 4% → 2-hop 72%.
- HotpotQA questions already name their evidence, so similarity suffices.
- Hybrid was worse than the graph alone: it re-adds look-alike distractors.

### Slide 9 — Headline result (big statement slide)
2WikiMultiHopQA, Exact Match:
LLM alone **0.39** → Vector RAG **0.64** → GraphRAG **0.77**
- +13 points over vector RAG, with the same model and the same 10 paragraphs of context.
- Statistically significant: McNemar test, 16 vs 3 disagreeing questions, p = 0.004.
Visual: three large numbers with arrows; GraphRAG in orange.

### Slide 10 — Answer quality on all three benchmarks
| Benchmark | System | Exact Match | F1 | All gold retrieved |
|---|---|---|---|---|
| 2Wiki (100) | LLM alone | 0.39 | 0.49 | — |
| | Vector RAG | 0.64 | 0.71 | 0.66 |
| | **GraphRAG** | **0.77** | **0.83** | **0.99** |
| MuSiQue dev (20) | LLM alone | 0.30 | 0.33 | — |
| | Vector RAG | 0.50 | 0.55 | 0.30 |
| | **GraphRAG** | **0.55** | **0.62** | **0.45** |
| HotpotQA dev (20) | LLM alone | 0.30 | 0.47 | — |
| | Vector RAG | 0.55 | 0.76 | 1.00 |
| | GraphRAG | 0.55 | 0.74 | 1.00 |
Note: on the 20-question sets one question = 5 points. GraphRAG never scores below vector RAG.

### Slide 11 — Where the graph helps (2Wiki accuracy by question type)
Bar chart, 3 bars per type (LLM alone grey, Vector blue, GraphRAG orange):
| Question type | LLM alone | Vector RAG | GraphRAG |
|---|---|---|---|
| Bridge-comparison | 0.36 | 0.72 | **0.92** |
| Inference ("paternal grandfather") | 0.36 | 0.64 | **0.88** |
| Compositional ("birthplace of X's father") | 0.24 | 0.48 | **0.64** |
| Comparison (both entities named) | 0.76 | **0.96** | 0.92 |
MuSiQue 4-hop questions: vector 0.00 → GraphRAG 0.33.
Takeaway: the biggest gains are where the chain passes through unnamed entities.

### Slide 13 — Engineering on free tiers
- Measured real API limits (Cerebras: 5 requests/min, 1M tokens/day) and sized experiments to fit.
- Every LLM call is cached, so runs resume after quota limits, and results replay without API keys.
- Same-model fallback: Groq and Cerebras both serve gpt-oss-120b, so a fallback never mixes models.
- Gemini embeddings capped at ~1k/day → switched to local BGE (3 minutes for all paragraphs).
- Found and fixed a reproducibility bug (random set ordering changed prompts); results verified identical across runs.
- Unit tests for sentence splitting, fact scoring and name merging.

### Slide 14 — Limitations and next steps
Limitations:
- MuSiQue and HotpotQA on 20-question dev sets only.
- The model sometimes answers "unknown" despite having the evidence.
- Long chains break if one graph link is missing (10% of gold facts were not extracted).
- No global "theme" questions: community summaries were not built.
Next steps:
- Full-scale runs; a stricter answer prompt.
- Combine 2-hop and PageRank, or route by question type.
- Community summaries for global questions.

### Slide 15 — Conclusion
GraphRAG pays off when the reasoning runs through entities the question never names.
- 2Wiki: +13 Exact Match over vector RAG (0.64 → 0.77), p = 0.004.
- All needed paragraphs retrieved for 99% of questions vs 66%.
- Never below vector RAG on any benchmark.
Code, data and results: [GitHub link — add when published]
Thank you · Questions?
