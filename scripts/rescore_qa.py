"""Re-score saved answers (outputs/qa/<corpus>_<system>.jsonl) with the current metrics.
No LLM calls. Use after changing qa_metrics.py.

Run:  python scripts/rescore_qa.py twowiki
"""
import json
import sys
from collections import defaultdict

from graphrag.config import ROOT
from graphrag.qa_metrics import score_answer

corpus = sys.argv[1] if len(sys.argv) > 1 else "twowiki"
qa = ROOT / "outputs" / "qa"
qs = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "data/processed" / corpus / "questions.jsonl",
                                                          encoding="utf-8")}
summary = {}
for path in sorted(qa.glob(f"{corpus}_*.jsonl")):
    system = path.stem[len(corpus) + 1:]
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    for r in rows:
        q = qs[r["qid"]]
        r.update(score_answer(r["answer"], [q["answer"], *q.get("answer_aliases", [])]))
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    def mean(key, rs=rows):
        vals = [r[key] for r in rs if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    summary[system] = {"n": len(rows), "em": mean("em"), "f1": mean("f1"), "acc": mean("acc"),
                       "all_gold_retrieved": mean("all_gold_retrieved"),
                       "citation_precision": mean("citation_precision"),
                       "unknown": sum(r["answer"].strip().lower() in ("unknown", "") for r in rows),
                       "acc_by_type": {t: mean("acc", rs) for t, rs in sorted(by_type.items())}}
order = [s for s in ("none", "vector", "khop", "ppr", "hybrid") if s in summary]
(qa / f"{corpus}_summary.json").write_text(json.dumps({s: summary[s] for s in order}, indent=1), encoding="utf-8")

print(f"{corpus}\n{'system':8s}{'n':>5}{'EM':>7}{'F1':>7}{'Acc':>7}{'AllGold':>9}{'CitePrec':>10}{'unknown':>9}")
for s in order:
    v = summary[s]
    print(f"{s:8s}{v['n']:5d}{v['em']:7.2f}{v['f1']:7.2f}{v['acc']:7.2f}{(v['all_gold_retrieved'] or 0):9.2f}"
          f"{(v['citation_precision'] or 0):10.2f}{v['unknown']:9d}")
types = sorted({t for v in summary.values() for t in v["acc_by_type"]})
print(f"Acc by type:\n{'system':8s}" + "".join(f"{t[:14]:>16}" for t in types))
for s in order:
    print(f"{s:8s}" + "".join(f"{(summary[s]['acc_by_type'].get(t) or 0):16.2f}" for t in types))
