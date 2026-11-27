"""Steps 10-11 - generate answers for every system and score them (EM / F1 / Acc).

Resumable: LLM answers are cached; if the quota runs out the script writes what it has
and exits with code 2; re-run later to finish.

Output: outputs/qa/<corpus>_<system>.jsonl  and  outputs/qa/<corpus>_summary.json

Run:  python scripts/run_qa.py twowiki
      python scripts/run_qa.py musique_dev none vector khop
"""
import json
import sys
from collections import defaultdict

from tqdm import tqdm

from graphrag.config import CONFIG, ROOT
from graphrag.generation import answer
from graphrag.llm import AllRoutesFailed
from graphrag.qa_metrics import score_answer
from graphrag.retrieval import Retriever

corpus = sys.argv[1] if len(sys.argv) > 1 else "twowiki"
systems = sys.argv[2:] or CONFIG["generation"]["systems"]
qs = [json.loads(l) for l in open(ROOT / "data/processed" / corpus / "questions.jsonl", encoding="utf-8")]
R = Retriever(corpus)
out_dir = ROOT / "outputs" / "qa"
out_dir.mkdir(parents=True, exist_ok=True)

summary, stopped = {}, False
for system in systems:
    rows = []
    for q in tqdm(qs, desc=f"{corpus}/{system}"):
        seeds = R._seeds(q["question"]) if system not in ("none", "vector") else None
        try:
            a = answer(system, q["question"], R, seeds)
        except AllRoutesFailed as e:
            print(f"\nSTOPPED at {len(rows)}/{len(qs)} ({system}): quota? re-run later.\n{str(e)[:300]}")
            stopped = True
            break
        s = score_answer(a["answer"], [q["answer"], *q.get("answer_aliases", [])])
        gold = set(q["gold_doc_ids"])
        ret_docs = {R.chunk_by_id[c]["doc_id"] for c in a["retrieved"]}
        cit_docs = {R.chunk_by_id[c]["doc_id"] for c in a["citations"]}
        rows.append({"qid": q["qid"], "type": q["type"], "question": q["question"], "gold": q["answer"],
                     **a, **s,
                     "all_gold_retrieved": float(bool(gold) and gold <= ret_docs) if system != "none" else None,
                     "citation_precision": (len(cit_docs & gold) / len(cit_docs)) if cit_docs else None})
    with open(out_dir / f"{corpus}_{system}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if rows:
        def mean(key, rs=rows):
            vals = [r[key] for r in rs if r[key] is not None]
            return round(sum(vals) / len(vals), 3) if vals else None
        by_type = defaultdict(list)
        for r in rows:
            by_type[r["type"]].append(r)
        summary[system] = {"n": len(rows), "em": mean("em"), "f1": mean("f1"), "acc": mean("acc"),
                           "all_gold_retrieved": mean("all_gold_retrieved"),
                           "citation_precision": mean("citation_precision"),
                           "acc_by_type": {t: mean("acc", rs) for t, rs in sorted(by_type.items())}}
    if stopped:
        break

prev = out_dir / f"{corpus}_summary.json"
old = json.loads(prev.read_text(encoding="utf-8")) if prev.exists() else {}
old.update(summary)
prev.write_text(json.dumps(old, indent=1), encoding="utf-8")

print(f"\n{corpus}  ({len(qs)} questions)")
print(f"{'system':8s}{'n':>5}{'EM':>7}{'F1':>7}{'Acc':>7}{'AllGold':>9}{'CitePrec':>10}")
for s, v in old.items():
    print(f"{s:8s}{v['n']:5d}{v['em']:7.2f}{v['f1']:7.2f}{v['acc']:7.2f}"
          f"{(v['all_gold_retrieved'] or 0):9.2f}{(v['citation_precision'] or 0):10.2f}")
types = sorted({t for v in old.values() for t in v["acc_by_type"]})
print(f"\nAcc by type:\n{'system':8s}" + "".join(f"{t[:14]:>16}" for t in types))
for s, v in old.items():
    print(f"{s:8s}" + "".join(f"{(v['acc_by_type'].get(t) or 0):16.2f}" for t in types))
sys.exit(2 if stopped else 0)
