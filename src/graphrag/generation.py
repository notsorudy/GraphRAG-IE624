"""Step 10 - context construction + answer generation.

Systems:
  none    : the LLM answers from its own knowledge (no retrieval)
  vector  : top-k chunks by embedding similarity                         (baseline RAG)
  khop    : top-k chunks from the k-hop graph retriever + a block of
            "knowledge graph facts" (relations and attributes of the question's
            entities and their neighbours)                                 (GraphRAG)

The model returns JSON {"answer": short phrase, "citations": [passage numbers]}.
"""
from __future__ import annotations

import json

from .config import CONFIG
from .llm import call
from .retrieval import Retriever

GCFG = CONFIG["generation"]

SYSTEM = """You answer multi-hop questions. Reason step by step silently, then reply with ONLY JSON:
{"answer": "<short answer>", "citations": [<numbers of the passages you used>]}
The answer must be as short as possible: an entity name, a date, a number, or "yes"/"no" -
never a sentence. For "which/who ... first/older/earlier" questions answer with the name.
If the passages are not enough, use your best judgement but still give a short answer."""


def graph_facts(R: Retriever, seeds: dict, max_lines: int) -> list[str]:
    """Relations and attributes around the seed entities (seeds first, then 1-hop neighbours)."""
    lines, seen = [], set()
    # sorted(): sets iterate in a random order per process; sorting makes prompts reproducible
    order = list(seeds) + [m for n in seeds for m in sorted(R.relation_adj[n]) if m not in seeds]
    for n in order:
        if len(lines) >= max_lines:
            break
        d = R.G.nodes[n]
        if d["attributes"] and n not in seen:
            attrs = "; ".join(f"{k}={v}" for k, v in list(d["attributes"].items())[:6])
            lines.append(f"{d['name']} [{d['type']}]: {attrs}")
        seen.add(n)
        for _, v, e in R.G.out_edges(n, data=True):
            if e["kind"] == "relation" and (n, e["label"], v) not in seen:
                seen.add((n, e["label"], v))
                lines.append(f"{d['name']} --{e['label']}--> {R.G.nodes[v]['name']}")
        for u, _, e in R.G.in_edges(n, data=True):
            if e["kind"] == "relation" and (u, e["label"], n) not in seen:
                seen.add((u, e["label"], n))
                lines.append(f"{R.G.nodes[u]['name']} --{e['label']}--> {d['name']}")
    return lines[:max_lines]


def build_prompt(system: str, question: str, R: Retriever | None, k: int, seeds=None):
    """Returns (user prompt, chunk ids in passage order)."""
    if system == "none":
        return f"Question: {question}", []
    ranked, info = R.retrieve(system, question, k, seeds)
    cids = [c for c, _ in ranked]
    passages = "\n\n".join(f"[{i}] {R.chunk_by_id[c]['text']}" for i, c in enumerate(cids, 1))
    parts = [f"Passages:\n{passages}"]
    if system != "vector":
        facts = graph_facts(R, info.get("seeds", {}), GCFG["max_graph_facts"])
        if facts:
            parts.append("Knowledge graph facts (extracted from the corpus):\n" + "\n".join(facts))
    parts.append(f"Question: {question}")
    return "\n\n".join(parts), cids


def answer(system: str, question: str, R: Retriever | None, seeds=None) -> dict:
    prompt, cids = build_prompt(system, question, R, GCFG["k"], seeds)
    res = call("generation", [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
               json_mode=True, max_tokens=GCFG["max_tokens"])
    try:
        out = json.loads(res.text)
        ans = str(out.get("answer", "")).strip()
        cites = [cids[int(i) - 1] for i in out.get("citations", []) if str(i).isdigit() and 0 < int(i) <= len(cids)]
    except (json.JSONDecodeError, AttributeError, ValueError):
        ans, cites = res.text.strip()[:200], []
    return {"answer": ans, "citations": cites, "retrieved": cids, "provider": res.provider,
            "model": res.model, "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens}
