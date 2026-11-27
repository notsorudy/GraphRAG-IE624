"""Step 4 - run entity/relation extraction over a whole corpus.

Resumable: every LLM response is cached, so when the daily free quota runs out the
script stops cleanly; re-running it later skips everything already done.

Output: data/processed/<corpus>/extractions.jsonl, one line per chunk:
  {chunk_id, doc_id, entities, relations, provider, model}

Run:  python scripts/extract_corpus.py twowiki
      python scripts/extract_corpus.py twowiki hotpotqa musique arxiv
"""
import json
import sys
import time

from tqdm import tqdm

from graphrag.config import CONFIG, ROOT
from graphrag.extraction import batched, extract_batch, new_stats
from graphrag.llm import AllRoutesFailed

BS = CONFIG["extraction"]["batch_size"]

for name in sys.argv[1:] or ["twowiki"]:
    d = ROOT / "data" / "processed" / name
    chunks = [json.loads(l) for l in open(d / "chunks.jsonl", encoding="utf-8")]
    by_id = {c["chunk_id"]: c for c in chunks}
    stats, results, t0, stopped = new_stats(), {}, time.time(), None
    skipped, consecutive_fail = [], 0

    bar = tqdm(list(batched(chunks, BS)), desc=f"extract {name}", unit="batch")
    for batch in bar:
        out = {}
        try:
            out = extract_batch(batch, stats=stats)
        except AllRoutesFailed as e:
            stopped = str(e)            # maybe quota, maybe one bad batch: try chunks singly
        # bad JSON / skipped chunk / failed batch: retry those chunks one at a time
        for c in batch:
            if c["chunk_id"] in out:
                continue
            try:
                out.update(extract_batch([c], stats=stats))
            except AllRoutesFailed as e:
                stopped = str(e)
        missing = [c["chunk_id"] for c in batch if c["chunk_id"] not in out]
        skipped += missing
        consecutive_fail = consecutive_fail + 1 if len(missing) == len(batch) else 0
        if consecutive_fail >= 3:       # three whole batches in a row failed: quota is gone
            break
        stopped = None if consecutive_fail == 0 else stopped
        results.update(out)
        bar.set_postfix(done=len(results), skipped=len(skipped), calls=stats["calls"])

    with open(d / "extractions.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            if c["chunk_id"] in results:
                f.write(json.dumps({"chunk_id": c["chunk_id"], "doc_id": c["doc_id"],
                                    **results[c["chunk_id"]]}, ensure_ascii=False) + "\n")

    n_ent = sum(len(v["entities"]) for v in results.values())
    n_rel = sum(len(v["relations"]) for v in results.values())
    providers = {}
    for v in results.values():
        providers[v["provider"]] = providers.get(v["provider"], 0) + 1
    print(f"\n{name}: {len(results)}/{len(chunks)} chunks extracted, {n_ent} entity mentions, "
          f"{n_rel} relations, by provider {providers}, {stats['calls'] - stats['cached_calls']} new calls, "
          f"{stats['prompt_tokens'] + stats['completion_tokens']:,} tokens, {time.time() - t0:.0f}s")
    if consecutive_fail >= 3:
        print(f"STOPPED (quota) - re-run later to resume.\n{stopped}")
        sys.exit(2)
    if skipped:
        print(f"WARNING: {len(skipped)} chunks failed even singly and were skipped "
              f"(re-run to retry): {skipped[:5]}")

    stats_path = ROOT / "data" / "processed" / "stats.json"
    all_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    all_stats.setdefault(name, {})["extraction"] = dict(
        chunks=len(results), entity_mentions=n_ent, relations=n_rel, by_provider=providers,
        dangling_dropped=stats["dangling"], bad_json=stats["bad_json"])
    stats_path.write_text(json.dumps(all_stats, indent=2, ensure_ascii=False), encoding="utf-8")
