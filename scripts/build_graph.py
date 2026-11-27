"""Step 5 - build the knowledge graph for a corpus (entity resolution + graph).

Writes outputs/graphs/<corpus>.json and prints stats + sample merged clusters.
With --ablation it also builds the rules-only graph for comparison.

Run:  python scripts/build_graph.py twowiki [--ablation]
"""
import json
import sys

from graphrag.config import ROOT
from graphrag.graph import build_graph, graph_stats, save_graph

args = [a for a in sys.argv[1:] if not a.startswith("--")]
for corpus in args or ["twowiki"]:
    G = build_graph(corpus)
    save_graph(G, ROOT / "outputs" / "graphs" / f"{corpus}.json")
    st = graph_stats(G)
    print(f"\n== {corpus}")
    for k, v in st.items():
        print(f"  {k}: {v}")

    # show merged entities that were known under several names
    multi = sorted(((len(d["aliases"]), d["name"], d["aliases"][:6]) for _, d in G.nodes(data=True)
                    if d["kind"] == "entity" and d["aliases"]), reverse=True)
    print("  sample merged entities (name <- other names):")
    for _, name, al in multi[:12]:
        print(f"    {name}  <-  {al}")

    if "--ablation" in sys.argv:
        G0 = build_graph(corpus, use_embeddings=False)
        st0 = graph_stats(G0)
        print(f"  [rules only] entities={st0['entities']} relation_edges={st0['relation_edges']} "
              f"largest_component={st0['largest_component']} isolated={st0['isolated_entities']}")
        st["rules_only"] = {k: st0[k] for k in ("entities", "relation_edges", "largest_component", "isolated_entities")}

    sp = ROOT / "data" / "processed" / "stats.json"
    all_stats = json.loads(sp.read_text(encoding="utf-8"))
    all_stats.setdefault(corpus, {})["graph"] = st
    sp.write_text(json.dumps(all_stats, indent=2, ensure_ascii=False), encoding="utf-8")
