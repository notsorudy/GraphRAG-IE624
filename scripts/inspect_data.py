"""Print one sample question per type with its gold paragraphs, for a benchmark.

Run:  python scripts/inspect_data.py musique
"""
import json
import sys

from graphrag.config import ROOT

name = sys.argv[1] if len(sys.argv) > 1 else "musique"
d = ROOT / "data" / "processed" / name
corpus = {c["doc_id"]: c for c in map(json.loads, open(d / "corpus.jsonl", encoding="utf-8"))}
questions = [json.loads(l) for l in open(d / "questions.jsonl", encoding="utf-8")]

seen = set()
for q in questions:
    if q["type"] in seen:
        continue
    seen.add(q["type"])
    print(f"\n[{q['type']}] Q: {q['question']}\n   A: {q['answer']}")
    for step in q.get("decomposition", []):
        print(f"   hop: {step['question']}  ->  {step['answer']}")
    for t in q.get("gold_triples", []):
        print(f"   gold triple: {t}")
    for gid in q["gold_doc_ids"]:
        c = corpus[gid]
        print(f"   gold [{c['title']}] {c['text'][:150]}...")
