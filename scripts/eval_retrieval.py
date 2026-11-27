"""Steps 7-9 - compare retrievers by Recall@k against the gold paragraphs (no LLM judge needed).

Recall@k   = fraction of a question's gold paragraphs found in the top-k chunks (averaged)
AllGold@k  = fraction of questions with ALL gold paragraphs in the top-k (needed to answer multi-hop)

Run:  python scripts/eval_retrieval.py twowiki
"""
import json
import sys
from collections import defaultdict

from graphrag.config import ROOT
from graphrag.retrieval import Retriever

corpus = sys.argv[1] if len(sys.argv) > 1 else "twowiki"
METHODS = ["vector", "khop", "ppr", "hybrid"]
KS = [2, 5, 10]

R = Retriever(corpus)
qs = [json.loads(l) for l in open(ROOT / "data/processed" / corpus / "questions.jsonl", encoding="utf-8")]
_ = R.chunk_vecs, R.name_index, R.simple_graph          # build indexes once

rows, per_type, details = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list)), []
no_seed = 0
for qi, q in enumerate(qs):
    gold = set(q["gold_doc_ids"])
    seeds = R._seeds(q["question"])                     # one LLM call per question, shared by graph methods
    no_seed += not seeds[1]
    rec = {"qid": q["qid"], "type": q["type"], "mentions": seeds[0],
           "seeds": [R.G.nodes[n]["name"] for n in seeds[1]]}
    for m in METHODS:
        ranked, _ = R.retrieve(m, q["question"], max(KS) * 2, seeds)
        docs = list(dict.fromkeys(R.chunk_by_id[c]["doc_id"] for c, _ in ranked))  # unique docs, rank order
        for k in KS:
            top = set(docs[:k])
            r = len(gold & top) / len(gold)
            rows[m][f"R@{k}"].append(r)
            rows[m][f"All@{k}"].append(float(gold <= top))
            per_type[m][q["type"]].append(float(gold <= set(docs[:5])))
        rec[m] = docs[:5]
    details.append(rec)
    if (qi + 1) % 20 == 0:
        print(f"  {qi + 1}/{len(qs)} questions", flush=True)

print(f"\n{corpus}: {len(qs)} questions, {no_seed} without any linked entity (graph methods fall back to vector)\n")
hdr = "".join(f"{f'R@{k}':>8}" for k in KS) + "".join(f"{f'All@{k}':>8}" for k in KS)
print(f"{'method':8s}{hdr}")
summary = {}
for m in METHODS:
    vals = {key: sum(v) / len(v) for key, v in rows[m].items()}
    summary[m] = vals
    print(f"{m:8s}" + "".join(f"{vals[f'R@{k}']:8.2f}" for k in KS) + "".join(f"{vals[f'All@{k}']:8.2f}" for k in KS))
types = sorted(per_type["vector"])
print(f"\nAll@5 by question type:\n{'method':8s}" + "".join(f"{t[:14]:>16}" for t in types))
for m in METHODS:
    print(f"{m:8s}" + "".join(f"{sum(per_type[m][t]) / len(per_type[m][t]):16.2f}" for t in types))

out = ROOT / "outputs" / "retrieval"
out.mkdir(parents=True, exist_ok=True)
(out / f"{corpus}_summary.json").write_text(json.dumps(
    {"summary": summary, "by_type_all5": {m: {t: sum(v) / len(v) for t, v in per_type[m].items()} for m in METHODS},
     "no_seed": no_seed}, indent=1), encoding="utf-8")
(out / f"{corpus}_details.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in details),
                                             encoding="utf-8")
