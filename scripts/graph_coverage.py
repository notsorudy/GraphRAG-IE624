"""Step 5 check: does the graph contain the reasoning paths of the 2Wiki questions?

For every gold triple (head, relation, tail) of the 100 2Wiki questions:
  - entity-entity triple: covered if head and tail map to graph nodes joined by a relation edge
  - literal triple (date etc.): covered if the head node carries the value as an attribute
A question's path is COMPLETE if all its gold triples are covered.

Compares resolution variants: rules only vs rules + guarded embeddings.
Run:  python scripts/graph_coverage.py
"""
import json
from collections import defaultdict

from graphrag.config import ROOT
from graphrag.extraction import norm_name
from graphrag.graph import build_graph
from graphrag.triple_eval import fix_mojibake, names_match, parse_date, value_match

qs = [json.loads(l) for l in open(ROOT / "data/processed/twowiki/questions.jsonl", encoding="utf-8")]


def coverage(G):
    ents = {n: d for n, d in G.nodes(data=True) if d["kind"] == "entity"}
    index = defaultdict(set)              # first token -> nodes, to keep matching fast
    for n, d in ents.items():
        for name in [d["name"], *d["aliases"]]:
            toks = norm_name(name).split()
            if toks:
                index[toks[0]].add(n)

    def nodes_for(name):
        name = fix_mojibake(name)
        toks = norm_name(name).split()
        cands = set().union(*(index.get(t, set()) for t in toks)) if toks else set()
        return {n for n in cands if any(names_match(x, name) for x in [ents[n]["name"], *ents[n]["aliases"]])}

    adj = defaultdict(set)
    for u, v, d in G.edges(data=True):
        if d["kind"] == "relation":
            adj[u].add(v)
            adj[v].add(u)

    tri_ok = tri_n = q_ok = 0
    by_type = defaultdict(lambda: [0, 0])
    for q in qs:
        all_ok = True
        for h, r, t in q["gold_triples"]:
            hs = nodes_for(h)
            if parse_date(t) or not nodes_for(t):
                ok = any(value_match(str(v), t) for n in hs for v in ents[n]["attributes"].values()) or \
                     any(names_match(ents[m]["name"], t) for n in hs for m in adj[n])
            else:
                ts = nodes_for(t)
                ok = any(m in adj[n] for n in hs for m in ts)
            tri_n += 1
            tri_ok += ok
            all_ok &= ok
        q_ok += all_ok
        by_type[q["type"]][0] += all_ok
        by_type[q["type"]][1] += 1
    return dict(triples=f"{tri_ok}/{tri_n} ({tri_ok / tri_n:.0%})", complete_paths=f"{q_ok}/{len(qs)}",
                by_type={k: f"{a}/{b}" for k, (a, b) in sorted(by_type.items())})


for label, use_emb in [("rules only", False), ("rules + embeddings", True)]:
    print(f"{label:20s}", coverage(build_graph("twowiki", use_embeddings=use_emb)))
