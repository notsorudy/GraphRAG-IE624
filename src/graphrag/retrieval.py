"""Steps 7-9 - retrievers over one corpus.

  vector  : cosine(question, chunk) with BGE embeddings              (baseline RAG)
  khop    : question entities -> seed nodes -> k-hop walk over relation edges;
            chunk score = sum of (decayed) scores of the entities it mentions
  ppr     : Personalized PageRank from the seed nodes over the entity+chunk graph
            (HippoRAG); chunk score = its PageRank mass
  hybrid  : reciprocal-rank fusion of vector and ppr

Every retriever returns a ranked list of (chunk_id, score) plus debug info.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from functools import cached_property

import networkx as nx
import numpy as np

from .config import CONFIG, ROOT
from .embeddings import embed
from .extraction import norm_name
from .graph import load_graph
from .llm import call

RCFG = CONFIG["retrieval"]

QUERY_PROMPT = """List the named entities mentioned in this question: people, films, books, songs,
albums, organisations, places, events, awards, works, concepts. Copy each name exactly as written
(keep titles in full). Do not include generic words like "film" or "director".
Return ONLY JSON: {{"entities": ["...", "..."]}}

Question: {q}"""


class Retriever:
    def __init__(self, corpus: str):
        self.corpus = corpus
        d = ROOT / "data" / "processed" / corpus
        self.chunks = [json.loads(l) for l in open(d / "chunks.jsonl", encoding="utf-8")]
        self.chunk_ids = [c["chunk_id"] for c in self.chunks]
        self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        self.G = load_graph(corpus)

    # ------------------------------------------------------------ indexes (built lazily, cached)
    @cached_property
    def chunk_vecs(self) -> np.ndarray:
        return embed([c["text"] for c in self.chunks], show_progress=True)

    @cached_property
    def name_index(self):
        """All entity names + aliases -> (vectors, node ids)."""
        names, nodes = [], []
        for n, d in self.G.nodes(data=True):
            if d["kind"] == "entity":
                for nm in dict.fromkeys([d["name"], *d["aliases"]]):
                    names.append(nm)
                    nodes.append(n)
        return embed(names), nodes, names

    @cached_property
    def simple_graph(self) -> nx.Graph:
        """Undirected weighted graph of entity + chunk nodes for traversal / PageRank."""
        S = nx.Graph()
        S.add_nodes_from(self.G.nodes)
        for u, v, d in self.G.edges(data=True):
            w = d.get("weight", 1.0) if d["kind"] == "relation" else 1.0
            if S.has_edge(u, v):
                S[u][v]["weight"] += w
            else:
                S.add_edge(u, v, weight=w)
        return S

    @cached_property
    def relation_adj(self):
        adj = defaultdict(set)
        for u, v, d in self.G.edges(data=True):
            if d["kind"] == "relation":
                adj[u].add(v)
                adj[v].add(u)
        return adj

    # ------------------------------------------------------------ query side
    def question_entities(self, question: str) -> list[str]:
        r = call("query_entities", QUERY_PROMPT.format(q=question), json_mode=True, max_tokens=1500)
        try:
            ents = json.loads(r.text).get("entities", [])
            return [str(e).strip() for e in ents if str(e).strip()]
        except (json.JSONDecodeError, AttributeError):
            return []

    def link(self, mentions: list[str]) -> dict[str, float]:
        """Map question entity strings to graph nodes: {node: similarity}."""
        V, nodes, names = self.name_index
        if not mentions:
            return {}
        if not hasattr(self, "_exact"):
            self._exact = defaultdict(set)
            for i, nm in enumerate(names):
                self._exact[norm_name(nm)].add(nodes[i])
                base = re.sub(r"\s*\([^)]*\)", "", nm)      # "X (film)" also matches "X"
                if base != nm:
                    self._exact[norm_name(base)].add(nodes[i])
        seeds = {}
        for m, qv in zip(mentions, embed(mentions)):
            for n in sorted(self._exact.get(norm_name(m), ())):  # exact name/alias match
                seeds[n] = 1.0
            sims = V @ qv
            picked = set()
            for i in np.argsort(-sims)[:50]:                       # best distinct nodes above threshold
                if sims[i] < RCFG["link_threshold"] or len(picked) >= RCFG["link_top"]:
                    break
                if nodes[i] not in picked:
                    picked.add(nodes[i])
                    seeds[nodes[i]] = max(seeds.get(nodes[i], 0.0), float(sims[i]))
        return seeds

    # ------------------------------------------------------------ retrievers
    def vector(self, question: str, k: int = 10):
        qv = embed([question], query=True)[0]
        s = self.chunk_vecs @ qv
        order = np.argsort(-s)[:k]
        return [(self.chunk_ids[i], float(s[i])) for i in order], {"vec_scores": s}

    def _seeds(self, question: str):
        mentions = self.question_entities(question)
        return mentions, self.link(mentions)

    def khop(self, question: str, k: int = 10, seeds=None):
        mentions, seeds = seeds if seeds else self._seeds(question)
        _, info = self.vector(question, k)
        vec = info["vec_scores"]
        if not seeds:
            return self.vector(question, k)[0], {"mentions": mentions, "seeds": {}, "fallback": True}
        score, frontier = dict(seeds), dict(seeds)
        for hop in range(1, RCFG["khop"] + 1):
            nxt = {}
            for n, s in frontier.items():
                for m in sorted(self.relation_adj[n]):     # sorted: deterministic across runs
                    v = s * 0.5
                    if v > score.get(m, 0):
                        nxt[m] = max(nxt.get(m, 0), v)
            score.update(nxt)
            frontier = nxt
        chunk_score = defaultdict(float)
        for n, s in score.items():
            for cid in self.G.nodes[n]["chunk_ids"]:
                chunk_score[cid] += s
        idx = {c: i for i, c in enumerate(self.chunk_ids)}
        ranked = sorted(self.chunk_ids, key=lambda c: (-(chunk_score.get(c, 0) + 1e-3 * vec[idx[c]])))
        return [(c, chunk_score.get(c, 0)) for c in ranked[:k]], {"mentions": mentions, "seeds": seeds}

    def ppr(self, question: str, k: int = 10, seeds=None):
        mentions, seeds = seeds if seeds else self._seeds(question)
        if not seeds:
            return self.vector(question, k)[0], {"mentions": mentions, "seeds": {}, "fallback": True}
        pr = nx.pagerank(self.simple_graph, alpha=RCFG["ppr_alpha"], personalization=seeds, weight="weight")
        _, info = self.vector(question, k)
        vec = info["vec_scores"]
        ranked = sorted(range(len(self.chunk_ids)),
                        key=lambda i: -(pr.get("C:" + self.chunk_ids[i], 0) + 1e-6 * vec[i]))
        return ([(self.chunk_ids[i], pr.get("C:" + self.chunk_ids[i], 0)) for i in ranked[:k]],
                {"mentions": mentions, "seeds": seeds})

    def hybrid(self, question: str, k: int = 10, seeds=None):
        n = len(self.chunk_ids)
        v, _ = self.vector(question, n)
        p, info = self.ppr(question, n, seeds)
        rrf = defaultdict(float)
        for rank, (c, _) in enumerate(v):
            rrf[c] += 1 / (RCFG["rrf_k"] + rank)
        for rank, (c, _) in enumerate(p):
            rrf[c] += 1 / (RCFG["rrf_k"] + rank)
        ranked = sorted(rrf.items(), key=lambda x: -x[1])[:k]
        return ranked, info

    def retrieve(self, method: str, question: str, k: int = 10, seeds=None):
        if method == "vector":
            return self.vector(question, k)
        return getattr(self, method)(question, k, seeds)
