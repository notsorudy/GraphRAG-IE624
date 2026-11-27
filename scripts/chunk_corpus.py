"""Step 3 - turn every corpus.jsonl into chunks.jsonl.

Run:  python scripts/chunk_corpus.py            (all corpora)
      python scripts/chunk_corpus.py arxiv      (one corpus)
"""
import json
import sys

import numpy as np

from graphrag.chunking import chunk_document
from graphrag.config import CONFIG, ROOT

names = sys.argv[1:] or ["hotpotqa", "twowiki", "musique", "arxiv"]
stats_path = ROOT / "data" / "processed" / "stats.json"
stats = json.loads(stats_path.read_text(encoding="utf-8"))

example = None
for name in names:
    d = ROOT / "data" / "processed" / name
    docs = [json.loads(l) for l in open(d / "corpus.jsonl", encoding="utf-8")]
    chunks = [c for doc in docs for c in chunk_document(doc)]
    with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    toks = np.array([c["n_tokens"] for c in chunks])
    split_docs = len({c["doc_id"] for c in chunks if c["n_pieces"] > 1})
    s = dict(docs=len(docs), chunks=len(chunks), split_docs=split_docs,
             mean_tokens=round(float(toks.mean()), 1), max_tokens=int(toks.max()),
             total_tokens=int(toks.sum()))
    stats.setdefault(name, {})["chunking"] = s
    print(f"{name:9s} {s}")
    if example is None and split_docs:
        example = [c for c in chunks if c["n_pieces"] > 1][:2]

stats["_chunking_config"] = CONFIG["chunking"]
stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

if example:
    print("\nExample of a split document (first two pieces, start and end of each):")
    for c in example:
        print(f"\n--- {c['chunk_id']}  ({c['n_tokens']} tokens)\n{c['text'][:200]}\n   ...\n{c['text'][-160:]}")
