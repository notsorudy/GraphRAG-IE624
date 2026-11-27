"""Step 4 experiment: chunks per call (1 / 4 / 8) and gleaning, scored on 2Wiki gold triples.

Test set = chunks of the gold paragraphs of the 2WikiMultiHopQA dev questions.
Results -> outputs/step4/  (one JSON of extractions per variant + summary.json)

Run:  python scripts/extraction_experiment.py
"""
import json
import random
import time

from graphrag.config import ROOT
from graphrag.extraction import batched, extract_batch, new_stats
from graphrag.triple_eval import score

import sys

ALL_VARIANTS = [  # name, chunks per call, gleaning
    ("batch1", 1, False),
    ("batch4", 4, False),
    ("batch8", 8, False),
    ("batch4+glean", 4, True),
]
# optional: python scripts/extraction_experiment.py <tag> batch4 batch8  -> run a subset, save as <tag>_*
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
VARIANTS = [v for v in ALL_VARIANTS if v[0] in sys.argv[2:]] or ALL_VARIANTS

d = ROOT / "data" / "processed" / "twowiki"
qs = [json.loads(l) for l in open(d / "questions_dev.jsonl", encoding="utf-8")]
gold_docs = {g for q in qs for g in q["gold_doc_ids"]}
gold_triples = [t for q in qs for t in q["gold_triples"]]
chunks = [c for c in map(json.loads, open(d / "chunks.jsonl", encoding="utf-8")) if c["doc_id"] in gold_docs]
random.Random(42).shuffle(chunks)  # mimic arbitrary batch neighbours in the real run
print(f"test set: {len(qs)} dev questions, {len(chunks)} gold chunks, {len(gold_triples)} gold triples\n")

out_dir = ROOT / "outputs" / "step4"
out_dir.mkdir(parents=True, exist_ok=True)
summary = {}
for name, bs, glean in VARIANTS:
    stats, extracted, t0 = new_stats(), {}, time.time()
    for batch in batched(chunks, bs):
        extracted.update(extract_batch(batch, glean=glean, stats=stats))
    sc = score(extracted, gold_triples)
    n = len(chunks)
    row = dict(
        chunks_per_call=bs, glean=glean,
        triple_recall=round(sc["triple_recall"], 3), entity_recall=round(sc["entity_recall"], 3),
        found=f"{sc['n_found']}/{sc['n_gold']}",
        calls=stats["calls"], calls_per_chunk=round(stats["calls"] / n, 2),
        tokens_per_chunk=round((stats["prompt_tokens"] + stats["completion_tokens"]) / n),
        entities_per_chunk=round(sc["entities"] / n, 1), relations_per_chunk=round(sc["relations"] / n, 1),
        dangling=stats["dangling"], bad_json=stats["bad_json"], missing_chunks=stats["missing_chunks"],
        cached_calls=stats["cached_calls"], seconds=round(time.time() - t0),
    )
    summary[name] = {**row, "missed": sc["missed"]}
    (out_dir / f"{TAG + '_' if TAG else ''}{name}.json").write_text(json.dumps(extracted, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{name:13s} " + "  ".join(f"{k}={v}" for k, v in row.items()), flush=True)

(out_dir / f"{TAG + '_' if TAG else ''}summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
best = max(summary, key=lambda k: summary[k]["triple_recall"])
print(f"\nmissed gold triples for {best}:")
for m in summary[best]["missed"]:
    print("  ", m)
