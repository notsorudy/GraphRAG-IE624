"""Step 5 - entity resolution + knowledge-graph construction.

Input : extractions.jsonl (entity/relation MENTIONS per chunk) + chunks.jsonl
Output: a NetworkX MultiDiGraph with
  entity nodes  "E:<i>"  {kind=entity, name, type, aliases, descriptions, attributes, chunk_ids}
  chunk nodes   "C:<id>" {kind=chunk, title, text, doc_id}
  relation edges   E -> E  {kind=relation, label, descriptions, chunk_ids, weight}
  mention edges    E -> C  {kind=mentioned_in}

Resolution (union-find over mentions):
  1. exact   - same normalised name, compatible types
  2. alias   - one mention's alias == another mention's name, compatible types
  3. embed   - same type, cosine(name embeddings) >= threshold, and a name guard:
               numbers / Roman numerals must agree ("Konrad III" != "Konrad II"),
               and the names must share at least one token or be alias-linked.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

import networkx as nx
import numpy as np

from .config import CONFIG, ROOT
from .embeddings import embed
from .extraction import norm_name

RCFG = CONFIG["resolution"]
ROMAN = re.compile(r"^(?=[ivxlcdm]+$)m{0,3}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$")


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[b] = a
            return True
        return False


def _compatible(t1: str, t2: str) -> bool:
    return t1 == t2 or "OTHER" in (t1, t2)


ORDINAL = re.compile(r"^\d+(st|nd|rd|th)?$")
STOP = {"of", "the", "de", "von", "van", "der", "da", "di", "del", "la", "le", "and", "jr", "sr", "sir"}


def _numbers(name: str) -> set[str]:
    """Numbers, ordinals and Roman numerals: '10th Earl', 'Henry II', 'Apollo 11'."""
    toks = norm_name(name).split()
    return {t.rstrip("stndrh") if ORDINAL.match(t) else t
            for t in toks if ORDINAL.match(t) or (ROMAN.match(t) and t not in {"i", "v", "x", "l", "c", "d", "m"})}


def _words(name: str) -> list[str]:
    toks = norm_name(re.sub(r"\([^)]*\)", "", name)).split()
    return [t for t in toks if t not in STOP and not ORDINAL.match(t) and not ROMAN.match(t)]


def _guard(a: str, b: str, typ: str = "PERSON") -> bool:
    """Strict lexical check before trusting an embedding match (family members share surnames
    and embed very similarly):
      - numbers / ordinals / Roman numerals identical ('10th Earl' != '1st Earl', 'II' != 'III')
      - the shorter name has >= 2 words (one-word names like 'Isa' only merge by exact name/alias)
      - every word of the shorter name matches a word of the longer one (equal or prefix: Ed~Edwin)
      - the longer name adds at most 2 words for people (middle names), 1 for anything else
        (blocks 'X University' ~ 'Alumni Association of X University')."""
    if _numbers(a) != _numbers(b):
        return False
    wa, wb = _words(a), _words(b)
    if min(len(wa), len(wb)) < 2:
        return False
    if abs(len(wa) - len(wb)) > (2 if typ == "PERSON" else 1):
        return False

    def covered(short, long_):
        return all(any(l == s or (len(s) >= 2 and l.startswith(s)) for l in long_) for s in short)
    if len(wa) == len(wb):
        return covered(wa, wb) or covered(wb, wa)
    return covered(wa, wb) if len(wa) < len(wb) else covered(wb, wa)


def load_mentions(corpus: str):
    d = ROOT / "data" / "processed" / corpus
    ex = [json.loads(l) for l in open(d / "extractions.jsonl", encoding="utf-8")]
    chunks = {c["chunk_id"]: c for c in map(json.loads, open(d / "chunks.jsonl", encoding="utf-8"))}
    mentions = []   # one per (chunk, entity)
    rels = []       # (chunk_id, source_name, target_name, label, description)
    for row in ex:
        for e in row["entities"]:
            mentions.append({**e, "chunk_id": row["chunk_id"]})
        for r in row["relations"]:
            rels.append((row["chunk_id"], r["source"], r["target"], r["label"], r["description"]))
    return mentions, rels, chunks


def resolve(mentions: list[dict], threshold: float | None = None, use_embeddings: bool = True):
    """Returns (cluster id per mention, merge counts per rule)."""
    threshold = threshold or RCFG["embedding_threshold"]
    uf, counts = UnionFind(len(mentions)), Counter()

    # 1) exact normalised name  2) alias
    by_name = defaultdict(list)
    for i, m in enumerate(mentions):
        by_name[norm_name(m["name"])].append(i)
    for idxs in by_name.values():
        for j in idxs[1:]:
            if _compatible(mentions[idxs[0]]["type"], mentions[j]["type"]):
                counts["exact"] += uf.union(idxs[0], j)
    for i, m in enumerate(mentions):
        for a in m.get("aliases", []):
            for j in by_name.get(norm_name(a), []):
                if _compatible(m["type"], mentions[j]["type"]):
                    counts["alias"] += uf.union(i, j)

    # 3) embedding similarity between DISTINCT names of the same type
    if use_embeddings:
        names = sorted({m["name"] for m in mentions})
        ntype = {}
        for m in mentions:
            ntype.setdefault(m["name"], Counter())[m["type"]] += 1
        ntype = {n: c.most_common(1)[0][0] for n, c in ntype.items()}
        V = embed(names)
        first = {}
        for i, m in enumerate(mentions):
            first.setdefault(m["name"], i)
        # names currently in each cluster (for the complete-link check)
        members = defaultdict(set)
        for i, m in enumerate(mentions):
            members[uf.find(i)].add(m["name"])
        for t in sorted(set(ntype.values()) - {"OTHER"}):
            idx = [k for k, n in enumerate(names) if ntype[n] == t]
            if len(idx) < 2:
                continue
            S = V[idx] @ V[idx].T
            np.fill_diagonal(S, 0)
            pairs = sorted(zip(*np.where(np.triu(S) >= threshold)), key=lambda p: -S[p])  # best first
            for a, b in pairs:
                na, nb = names[idx[a]], names[idx[b]]
                ra, rb = uf.find(first[na]), uf.find(first[nb])
                if ra == rb or not _guard(na, nb, t):
                    continue
                # complete link: EVERY name pair across the two clusters must pass the guard,
                # so a short name can't chain different people together
                if all(_guard(x, y, t) or norm_name(x) == norm_name(y)
                       for x in members[ra] for y in members[rb]):
                    uf.union(ra, rb)
                    members[uf.find(ra)] = members.pop(ra, set()) | members.pop(rb, set())
                    counts["embedding"] += 1

    cluster = [uf.find(i) for i in range(len(mentions))]
    return cluster, counts


def build_graph(corpus: str, threshold: float | None = None, use_embeddings: bool = True):
    mentions, rels, chunks = load_mentions(corpus)
    cluster, counts = resolve(mentions, threshold, use_embeddings)

    # canonical entity per cluster
    groups = defaultdict(list)
    for i, c in enumerate(cluster):
        groups[c].append(mentions[i])
    G = nx.MultiDiGraph(corpus=corpus)
    node_of_name_in_chunk = {}   # (chunk_id, norm name) -> node id, to attach relations
    for k, (cid, ms) in enumerate(groups.items()):
        nid = f"E:{k}"
        names = Counter(m["name"] for m in ms)
        name = max(names, key=lambda n: (names[n], len(n)))
        types = Counter(m["type"] for m in ms if m["type"] != "OTHER") or Counter(["OTHER"])
        attrs = defaultdict(Counter)
        for m in ms:
            for a, v in m["attributes"].items():
                attrs[a][v] += 1
        aliases = ({n for n in names if n != name} |
                   {a for m in ms for a in m.get("aliases", [])}) - {name}
        G.add_node(nid, kind="entity", name=name, type=types.most_common(1)[0][0],
                   aliases=sorted(aliases),
                   descriptions=list(dict.fromkeys(m["description"] for m in ms if m["description"]))[:5],
                   attributes={a: c.most_common(1)[0][0] for a, c in attrs.items()},
                   chunk_ids=sorted({m["chunk_id"] for m in ms}))
        for m in ms:
            node_of_name_in_chunk[(m["chunk_id"], norm_name(m["name"]))] = nid

    if CONFIG["graph"]["chunk_nodes"]:
        for cid, c in chunks.items():
            G.add_node(f"C:{cid}", kind="chunk", title=c["title"], text=c["text"], doc_id=c["doc_id"])
        for nid, data in list(G.nodes(data=True)):
            if data["kind"] == "entity":
                for cid in data["chunk_ids"]:
                    G.add_edge(nid, f"C:{cid}", kind="mentioned_in")

    merged = {}
    for cid, s, t, label, desc in rels:
        u, v = node_of_name_in_chunk.get((cid, norm_name(s))), node_of_name_in_chunk.get((cid, norm_name(t)))
        if not u or not v or u == v:
            continue
        k = (u, label, v)
        if k not in merged:
            merged[k] = {"descriptions": [], "chunk_ids": []}
        merged[k]["descriptions"].append(desc)
        merged[k]["chunk_ids"].append(cid)
    for (u, label, v), d in merged.items():
        G.add_edge(u, v, key=label, kind="relation", label=label,
                   descriptions=list(dict.fromkeys(d["descriptions"]))[:3],
                   chunk_ids=sorted(set(d["chunk_ids"])), weight=len(set(d["chunk_ids"])))

    G.graph["merges"] = dict(counts)
    G.graph["mentions"] = len(mentions)
    return G


def save_graph(G, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nx.node_link_data(G, edges="links"), ensure_ascii=False), encoding="utf-8")


def load_graph(corpus: str):
    p = ROOT / "outputs" / "graphs" / f"{corpus}.json"
    return nx.node_link_graph(json.loads(p.read_text(encoding="utf-8")), multigraph=True, directed=True,
                              edges="links")


def graph_stats(G) -> dict:
    ent = [n for n, d in G.nodes(data=True) if d["kind"] == "entity"]
    rel = [(u, v) for u, v, d in G.edges(data=True) if d["kind"] == "relation"]
    E = nx.Graph()
    E.add_nodes_from(ent)
    E.add_edges_from(rel)
    comps = sorted((len(c) for c in nx.connected_components(E)), reverse=True)
    deg = sorted(((E.degree(n), G.nodes[n]["name"]) for n in ent), reverse=True)
    return dict(
        mentions=G.graph["mentions"], entities=len(ent), merges=G.graph["merges"],
        relation_edges=len(rel), chunk_nodes=sum(1 for _, d in G.nodes(data=True) if d["kind"] == "chunk"),
        isolated_entities=sum(1 for n in ent if E.degree(n) == 0),
        largest_component=comps[0] if comps else 0, components=len(comps),
        types=dict(Counter(G.nodes[n]["type"] for n in ent).most_common()),
        top_hubs=[f"{name} ({d})" for d, name in deg[:10]],
    )
