"""Step 2 - data collection.

Downloads the three multi-hop QA benchmarks (HotpotQA, 2WikiMultiHopQA, MuSiQue)
and an arXiv domain corpus, then writes a uniform format to data/processed/:

  data/processed/<bench>/questions.jsonl      100 questions, stratified by type
  data/processed/<bench>/questions_dev.jsonl  20-question dev subset of those
  data/processed/<bench>/corpus.jsonl         pooled + de-duplicated paragraphs
  data/processed/arxiv/corpus.jsonl           ~300 paper abstracts
  data/processed/stats.json                   counts for the report

Raw API pages are cached in data/raw/, so re-running is free.

Run:  python scripts/download_data.py              (everything)
      python scripts/download_data.py twowiki      (one source)
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

from graphrag.config import CONFIG, ROOT

DCFG = CONFIG["data"]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
HF_API = "https://datasets-server.huggingface.co/rows"
PAGE = 100  # max rows per request allowed by the HuggingFace API


# ------------------------------------------------------------------ helpers
def http_json(url: str, tries: int = 8):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            wait = min(180, 5 * 2 ** i)
            ra = getattr(e, "headers", None) and e.headers.get("Retry-After")
            if ra and ra.isdigit():
                wait = max(wait, int(ra))
            print(f"    retry in {wait}s ({type(e).__name__}: {str(e)[:80]})")
            time.sleep(wait)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def doc_id(prefix: str, title: str, text: str) -> str:
    return f"{prefix}-{hashlib.sha1((title + chr(10) + text).encode('utf-8')).hexdigest()[:12]}"


def fetch_pool(name: str, hf: str, config: str, split: str) -> list[dict]:
    """Download a random pool of `pool_pages` pages (100 rows each) of a split via the
    HF datasets-server JSON API. Page choice uses the fixed seed; pages are cached."""
    cache = RAW / name
    cache.mkdir(parents=True, exist_ok=True)

    def page(off):
        p = cache / f"page_{off:06d}.json"
        if not p.exists():
            q = urllib.parse.urlencode(dict(dataset=hf, config=config, split=split, offset=off, length=PAGE))
            p.write_text(json.dumps(http_json(f"{HF_API}?{q}")), encoding="utf-8")
            time.sleep(2)  # be polite to the free API
        return json.loads(p.read_text(encoding="utf-8"))

    total = page(0)["num_rows_total"]
    offsets = list(range(0, total, PAGE))
    if len(offsets) > DCFG["pool_pages"]:
        offsets = sorted(random.Random(DCFG["seed"]).sample(offsets, DCFG["pool_pages"]))

    rows = []
    for i, off in enumerate(offsets, 1):
        rows += [r["row"] for r in page(off)["rows"]]
        if i % 5 == 0 or i == len(offsets):
            print(f"    {name}: {i}/{len(offsets)} pages ({len(rows)} rows of {total})")
    return rows


def stratified_sample(items: list[dict], key: str, n: int, seed: int) -> list[dict]:
    """Equal share per stratum; if a stratum is too small, the rest is filled from the others."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for it in items:
        groups[it[key]].append(it)
    for g in groups.values():
        rng.shuffle(g)
    strata = sorted(groups)
    quota = {s: n // len(strata) for s in strata}
    for s in strata[: n % len(strata)]:
        quota[s] += 1
    picked = []
    for s in strata:
        picked += groups[s][: quota[s]]
    leftovers = [it for s in strata for it in groups[s][quota[s]:]]
    rng.shuffle(leftovers)
    picked += leftovers[: n - len(picked)]
    rng.shuffle(picked)
    return picked


# ------------------------------------------------------------------ normalisers
# Each returns a list of questions in ONE shared format:
# {qid, question, answer, answer_aliases, type, paragraphs: [{title, text, is_gold}], extra}
def norm_hotpotqa(rows):
    out = []
    for r in rows:
        gold = set(r["supporting_facts"]["title"])
        paras = [
            {"title": t, "text": "".join(s).strip(), "is_gold": t in gold}
            for t, s in zip(r["context"]["title"], r["context"]["sentences"])
        ]
        out.append(dict(qid=r["id"], question=r["question"], answer=r["answer"], answer_aliases=[],
                        type=r["type"], paragraphs=paras, extra={"level": r["level"]}))
    return out


def norm_twowiki(rows):
    out = []
    for r in rows:
        gold = set(r["supporting_facts"]["title"])
        paras = [
            {"title": t, "text": " ".join(x.strip() for x in s).strip(), "is_gold": t in gold}
            for t, s in zip(r["context"]["title"], r["context"]["sentences"])
        ]
        out.append(dict(qid=r["id"], question=r["question"], answer=r["answer"], answer_aliases=[],
                        type=r["type"], paragraphs=paras,
                        extra={"gold_triples": r.get("evidences", [])}))
    return out


def norm_musique(rows):
    out = []
    for r in rows:
        if not r.get("answerable", True):
            continue
        hops = r["id"].split("__")[0][0] + "hop"          # 2hop / 3hop / 4hop
        paras = [
            {"title": p["title"], "text": p["paragraph_text"].strip(), "is_gold": p["is_supporting"]}
            for p in r["paragraphs"]
        ]
        out.append(dict(qid=r["id"], question=r["question"], answer=r["answer"],
                        answer_aliases=r.get("answer_aliases", []), type=hops, paragraphs=paras,
                        extra={"decomposition": [
                            {"question": d["question"], "answer": d["answer"]}
                            for d in r["question_decomposition"]]}))
    return out


NORMALISERS = {"hotpotqa": norm_hotpotqa, "twowiki": norm_twowiki, "musique": norm_musique}


def build_benchmark(name: str) -> dict:
    spec = DCFG["benchmarks"][name]
    print(f"\n== {name} ({spec['hf']})")
    questions = NORMALISERS[name](fetch_pool(name, spec["hf"], spec["config"], spec["split"]))
    sample = stratified_sample(questions, "type", DCFG["n_questions"], DCFG["seed"])
    dev = stratified_sample(sample, "type", DCFG["n_dev"], DCFG["seed"])
    dev_ids = {q["qid"] for q in dev}

    # pool every paragraph of the sampled questions into one shared corpus
    corpus, q_rows = {}, []
    for q in sample:
        gold_ids = []
        for p in q["paragraphs"]:
            if not p["text"]:
                continue
            did = doc_id(name, p["title"], p["text"])
            corpus.setdefault(did, {"doc_id": did, "title": p["title"], "text": p["text"], "source": name})
            if p["is_gold"]:
                gold_ids.append(did)
        q_rows.append(dict(qid=q["qid"], dataset=name, question=q["question"], answer=q["answer"],
                           answer_aliases=q["answer_aliases"], type=q["type"],
                           gold_doc_ids=gold_ids, dev=q["qid"] in dev_ids, **q["extra"]))

    d = OUT / name
    write_jsonl(d / "questions.jsonl", q_rows)
    write_jsonl(d / "questions_dev.jsonl", [q for q in q_rows if q["dev"]])
    write_jsonl(d / "corpus.jsonl", corpus.values())

    words = [len(c["text"].split()) for c in corpus.values()]
    stats = dict(
        pool_size=len(questions), questions=len(q_rows), dev=len(dev_ids),
        types=dict(Counter(q["type"] for q in q_rows)),
        dev_types=dict(Counter(q["type"] for q in q_rows if q["dev"])),
        corpus_docs=len(corpus), avg_gold_per_q=round(sum(len(q["gold_doc_ids"]) for q in q_rows) / len(q_rows), 2),
        avg_words_per_doc=round(sum(words) / len(words), 1), total_words=sum(words),
    )
    print(f"   {stats}")
    return stats


# ------------------------------------------------------------------ arXiv
ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def build_arxiv() -> dict:
    cfg = DCFG["arxiv"]
    print("\n== arxiv")
    cache = RAW / "arxiv"
    cache.mkdir(parents=True, exist_ok=True)
    papers = {}
    for qi, query in enumerate(cfg["queries"]):
        for start in range(0, cfg["n_papers"], 100):
            if len(papers) >= cfg["n_papers"]:
                break
            p = cache / f"q{qi}_{start:04d}.xml"
            if not p.exists():
                q = urllib.parse.urlencode(dict(search_query=query, start=start, max_results=100,
                                                sortBy="relevance", sortOrder="descending"))
                with urllib.request.urlopen(f"https://export.arxiv.org/api/query?{q}", timeout=60) as r:
                    p.write_bytes(r.read())
                time.sleep(3.1)  # arXiv API asks for >= 3 s between requests
            entries = ET.parse(p).getroot().findall("a:entry", ATOM)
            if not entries:
                break
            for e in entries:
                aid = e.findtext("a:id", "", ATOM).rsplit("/", 1)[-1]
                base = aid.split("v")[0]
                if base in papers or len(papers) >= cfg["n_papers"]:
                    continue
                title = " ".join(e.findtext("a:title", "", ATOM).split())
                abstract = " ".join(e.findtext("a:summary", "", ATOM).split())
                papers[base] = {
                    "doc_id": f"arxiv-{base}", "title": title, "text": abstract, "source": "arxiv",
                    "authors": [a.findtext("a:name", "", ATOM) for a in e.findall("a:author", ATOM)],
                    "published": e.findtext("a:published", "", ATOM)[:10],
                    "categories": [c.get("term") for c in e.findall("a:category", ATOM)],
                }
        print(f"   after query {qi + 1}: {len(papers)} papers")
    write_jsonl(OUT / "arxiv" / "corpus.jsonl", papers.values())
    words = [len(p["text"].split()) for p in papers.values()]
    years = Counter(p["published"][:4] for p in papers.values())
    stats = dict(corpus_docs=len(papers), avg_words_per_doc=round(sum(words) / len(words), 1),
                 total_words=sum(words), years=dict(sorted(years.items())))
    print(f"   {stats}")
    return stats


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    targets = sys.argv[1:] or ["hotpotqa", "twowiki", "musique", "arxiv"]
    stats_path = OUT / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    for t in targets:
        stats[t] = build_arxiv() if t == "arxiv" else build_benchmark(t)
    OUT.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {stats_path}")
