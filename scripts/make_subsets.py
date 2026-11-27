"""Deadline scope (decided 2026-11-20): reduced corpora that fit the free quota.

  hotpotqa_dev : the 20 dev questions + ONLY their own paragraphs (gold + distractors)
  musique_dev  : same for MuSiQue
  arxiv100     : the 100 most relevant arXiv abstracts (first query, relevance order)

Each becomes its own folder in data/processed/ with corpus/chunks/questions files, so
every later step treats it like any other corpus.

Run:  python scripts/make_subsets.py
"""
import json

from graphrag.config import ROOT

P = ROOT / "data" / "processed"


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# The full corpora don't record which question each paragraph came from, so rebuild
# the per-question paragraph lists from the raw pages via the same normaliser.
import download_data as dd  # noqa: E402  (scripts/ is on sys.path when run from there)

for name in ["hotpotqa", "musique"]:
    spec = dd.DCFG["benchmarks"][name]
    dev = read(P / name / "questions_dev.jsonl")
    dev_ids = {q["qid"] for q in dev}
    raw = dd.NORMALISERS[name](dd.fetch_pool(name, spec["hf"], spec["config"], spec["split"]))
    keep = set()
    for q in raw:
        if q["qid"] in dev_ids:
            keep |= {dd.doc_id(name, p["title"], p["text"]) for p in q["paragraphs"] if p["text"]}
    corpus = [c for c in read(P / name / "corpus.jsonl") if c["doc_id"] in keep]
    chunks = [c for c in read(P / name / "chunks.jsonl") if c["doc_id"] in keep]
    out = P / f"{name}_dev"
    write(out / "corpus.jsonl", corpus)
    write(out / "chunks.jsonl", chunks)
    write(out / "questions.jsonl", dev)
    assert all(g in keep for q in dev for g in q["gold_doc_ids"])
    print(f"{name}_dev: {len(dev)} questions, {len(corpus)} docs, {len(chunks)} chunks, "
          f"{sum(c['n_tokens'] for c in chunks):,} tokens")

arx = read(P / "arxiv" / "corpus.jsonl")[:100]
ids = {a["doc_id"] for a in arx}
chunks = [c for c in read(P / "arxiv" / "chunks.jsonl") if c["doc_id"] in ids]
write(P / "arxiv100" / "corpus.jsonl", arx)
write(P / "arxiv100" / "chunks.jsonl", chunks)
print(f"arxiv100: {len(arx)} docs, {len(chunks)} chunks, {sum(c['n_tokens'] for c in chunks):,} tokens")
