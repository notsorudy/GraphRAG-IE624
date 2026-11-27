# Gamma prompt — 10 slides first, then add 5 one by one

FINAL PLAN (agreed): **11 slides = PROMPT A (10 slides) + card B5 (Limitations).**
B1, B2 and B4 are BACKUP only (answer those topics out loud in Q&A); don't add them unless the talk is longer than 15 minutes.

STEP 1: In Gamma choose **Create → Generate**, set **10 cards**, **Presentation 16:9**, and paste the whole of PROMPT A.
STEP 2: Click "+" just before slide 10 (Conclusion) → "Add card with AI", and paste card **B5**. The deck becomes 11 slides, with Limitations as slide 10 and the Conclusion as slide 11.
Keep every number exactly as written.

=====================================================================
## PROMPT A — paste this (makes the first 10 slides)

Create a 10-slide academic project presentation titled "GraphRAG: Graph-Based Retrieval-Augmented Generation" for the course IE-624 Generative and Agentic AI at IIT Bombay. The audience is a professor and classmates who know machine learning basics.

Style rules for the whole deck:
- Clean, minimal academic look: navy text on an off-white background.
- Use ORANGE only for "GraphRAG (our method)" and BLUE only for "Vector RAG (baseline)"; grey for "LLM alone".
- No stock photos of people or robots. Use diagrams, icons, tables and bar charts.
- Short bullets (max 5–6 per slide).
- Keep every number EXACTLY as given; never invent numbers.
- Put longer explanations in the speaker notes.

Slide 1 — Title slide.
- Title: "GraphRAG: Graph-Based Retrieval-Augmented Generation".
- Subtitle: "Multi-hop question answering over a knowledge graph built automatically from text".
- Below: "IE-624 Generative and Agentic AI · IIT Bombay", "Akshat Sharma 23B0311 · Rudraksh Sharma 23B2496", "Under the guidance of Prof. Manjesh Kumar".
- Add a simple abstract network-graph illustration (dots connected by lines).

Slide 2 — The problem: why normal RAG fails on multi-hop questions.
- Explain that LLMs hallucinate, so RAG first retrieves supporting paragraphs, but standard vector RAG only retrieves paragraphs that LOOK SIMILAR to the question.
- Multi-hop questions need facts chained across documents through "bridge" entities that the question never names.
- Show this example as a small chain diagram: Question "Which film has the director born first, Muž, který stoupl v ceně or Valdez Is Coming?" → film paragraphs name the directors (Zdeněk Podskalský, Edwin Sherin) → the directors' own paragraphs give their birth years (1923, 1930) → answer: Muž, který stoupl v ceně.
- End with the fact: "Vector RAG retrieved all needed paragraphs for only 4% of such questions."

Slide 3 — Our approach: the GraphRAG pipeline, as a two-row flowchart.
- Row 1 "Indexing (once)": Paragraphs → Chunking (1 paragraph per chunk, title added) → LLM extracts entities, relations, dates, aliases → Entity resolution (merge duplicate names) → Knowledge graph (entity nodes + paragraph nodes) + embeddings.
- Row 2 "Answering (per question)": Question → find its entities → link them to graph nodes → 2-hop graph walk → top 10 paragraphs + graph facts → LLM answer with citations.
- Highlight "2-hop graph walk" and "LLM answer" in orange.

Slide 4 — Experimental setup. Show a table:
| Benchmark | Questions | Paragraphs | What it tests |
|---|---|---|---|
| 2WikiMultiHopQA | 100 | 837 | entity chains and comparisons |
| MuSiQue (dev) | 20 | 381 | 2–4 hop chains |
| HotpotQA (dev) | 20 | 200 | 2-hop, often answerable by similarity |

Beside the table, four short bullets:
- LLM: gpt-oss-120b (free Groq and Cerebras APIs, the same model on both).
- Embeddings: BGE-base, run locally.
- Built from scratch in Python + NetworkX, without LangChain.
- Free API quota (~1.2M tokens/day) limited MuSiQue and HotpotQA to 20-question dev sets.

Slide 5 — Building the knowledge graph.
- Two columns. Left, "Extraction":
  - an LLM reads 4 paragraphs per call and outputs entities and relations as JSON;
  - 10 entity types;
  - dates stored as attributes, not nodes;
  - aliases recorded;
  - measured against the benchmark's gold facts: 94% recall at about 1,500 tokens per paragraph.
- Right, "Entity resolution":
  - merges duplicate mentions so facts connect across paragraphs;
  - a strict guard stops family members from merging (naive similarity had fused the 1st–11th Earls of Shaftesbury into one node).
- Bottom row of three big stats for the 2WikiMultiHopQA graph:
  - "3,820 entities"
  - "3,651 relations"
  - "80 / 100 questions have their full reasoning path in the graph".

Slide 6 — Retrieval: four retrievers and their results.
- Top: four small cards:
  - Vector (baseline, similarity search);
  - 2-hop expansion (ours, highlighted orange: walk 2 hops from the question's entities, rank paragraphs by the entities they mention);
  - Personalized PageRank (HippoRAG method);
  - Hybrid (rank fusion of vector + PageRank).
- Below, a table titled "All gold paragraphs found in the top 10":

| Benchmark | Vector | 2-hop | PageRank | Hybrid |
|---|---|---|---|---|
| 2WikiMultiHopQA | 0.66 | 0.99 | 0.97 | 0.87 |
| MuSiQue (dev) | 0.30 | 0.45 | 0.50 | 0.55 |
| HotpotQA (dev) | 1.00 | 1.00 | 1.00 | 1.00 |

- One takeaway line: "On bridge questions, the graph raises full retrieval from 4% to 72%."

Slide 7 — Headline result (big statement slide).
- Only three huge numbers with arrows between them: "0.39 → 0.64 → 0.77", labelled "LLM alone", "Vector RAG", "GraphRAG" (GraphRAG in orange).
- Caption: "Exact Match on 2WikiMultiHopQA (100 questions)".
- Two short lines underneath:
  - "+13 points over vector RAG with the same model and the same 10 paragraphs of context";
  - "Statistically significant: McNemar test, p = 0.004".

Slide 8 — Answer quality on all three benchmarks. Show this table, with the GraphRAG rows highlighted in orange:

| Benchmark | System | Exact Match | F1 | All gold retrieved |
|---|---|---|---|---|
| 2Wiki (100) | LLM alone | 0.39 | 0.49 | — |
| 2Wiki (100) | Vector RAG | 0.64 | 0.71 | 0.66 |
| 2Wiki (100) | GraphRAG | 0.77 | 0.83 | 0.99 |
| MuSiQue dev (20) | LLM alone | 0.30 | 0.33 | — |
| MuSiQue dev (20) | Vector RAG | 0.50 | 0.55 | 0.30 |
| MuSiQue dev (20) | GraphRAG | 0.55 | 0.62 | 0.45 |
| HotpotQA dev (20) | LLM alone | 0.30 | 0.47 | — |
| HotpotQA dev (20) | Vector RAG | 0.55 | 0.76 | 1.00 |
| HotpotQA dev (20) | GraphRAG | 0.55 | 0.74 | 1.00 |

Footnote: "GraphRAG never scores below vector RAG. On the 20-question sets one question = 5 points."

Slide 9 — Where the graph helps: a grouped bar chart of 2WikiMultiHopQA accuracy by question type, 3 bars per group (LLM alone grey, Vector RAG blue, GraphRAG orange):

| Question type | LLM alone | Vector RAG | GraphRAG |
|---|---|---|---|
| Bridge-comparison | 0.36 | 0.72 | 0.92 |
| Inference | 0.36 | 0.64 | 0.88 |
| Compositional | 0.24 | 0.48 | 0.64 |
| Comparison | 0.76 | 0.96 | 0.92 |

Takeaways:
- "Biggest gains when the reasoning passes through entities the question never names."
- "On MuSiQue 4-hop questions: vector 0.00 → GraphRAG 0.33."

Slide 10 — Conclusion and thank you.
- Headline sentence: "GraphRAG pays off when the reasoning runs through entities the question never names."
- Three key-point cards:
  - "+13 Exact Match over vector RAG on 2Wiki (p = 0.004)";
  - "All needed paragraphs retrieved for 99% vs 66% of questions";
  - "Never below vector RAG on any benchmark".
- Then "Code & data: [GitHub link]" and "Thank you · Questions?".

=====================================================================
## PROMPT B — extra slides (add one at a time with "Add card with AI")

B1 — insert AFTER slide 5 ("Building the knowledge graph"):
Create a slide titled "Extraction design was measured, not guessed".
Show this table of an experiment against the benchmark's gold facts (53 paragraphs, 50 gold facts), with the chosen row highlighted orange:

| Setting | Gold facts found | Tokens per paragraph |
|---|---|---|
| Prompt v1, 1 paragraph per call | 86% | 2,191 |
| Prompt v1, 4 per call | 88% | 1,455 |
| Prompt v1 + second "gleaning" pass | 94% | 3,076 |
| Prompt v2, 4 per call (chosen) | 94% | 1,496 |
| Prompt v2, 8 per call | 68% | 1,175 |

Takeaway: "A better prompt matched a whole second LLM pass at half the cost; 8 per call broke the output."

B2 — insert AFTER B1:
Create a slide titled "Entity resolution: merging names without fusing families".
- Left, "Naive similarity merging" (grey): fused the 1st–11th Earls of Shaftesbury, the de Clare sisters, and Henry II with Edward II into single nodes. This is fatal for "paternal grandfather" questions.
- Right, "Our guarded merging" (orange): merge only when names are the same type, cosine similarity ≥ 0.82, numbers and ordinals identical, every word of the shorter name appears in the longer, and all names across both clusters agree.
- Example kept correctly: "David Armstrong-Jones = Viscount Linley".
- Add a small before/after graph illustration.

B4 — insert BEFORE the conclusion:
Create a slide titled "Engineering on free tiers" with six small icon cards:
- "Measured API limits and sized the experiments to fit";
- "Every LLM call cached, so runs resume and results replay without API keys";
- "Same-model fallback between Groq and Cerebras";
- "Switched to local embeddings when the Gemini free tier capped out";
- "Found and fixed a reproducibility bug in prompt ordering";
- "Unit tests for the tricky parts".

B5 — USE THIS ONE. Insert directly BEFORE the conclusion slide:
Create a slide titled "Limitations and next steps" with two columns.
- Limitations:
  - MuSiQue and HotpotQA tested on 20 questions only;
  - the model sometimes answers "unknown" despite having the evidence;
  - long chains break when one graph link is missing;
  - no community summaries for global questions.
- Next steps:
  - full-scale evaluation;
  - a stricter answer prompt;
  - combine 2-hop with PageRank or route by question type;
  - community summaries for theme-level questions.
