"""Reproduce the saved answers WITHOUT API keys, from the shipped replay cache only.

Points the main LLM cache at an empty temp file and blanks every API key, then
re-builds each prompt and looks it up in cache/replay_cache.sqlite. Every answer must
match outputs/qa/<corpus>_<system>.jsonl.

Run:  python -X utf8 scripts/check_replay.py            (all corpora)
      python -X utf8 scripts/check_replay.py twowiki
"""
import json
import os
import sys
import tempfile

for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "CEREBRAS_API_KEY"):
    os.environ[k] = ""                       # load_dotenv does not override existing vars

from graphrag.config import CONFIG, ROOT     # noqa: E402

CONFIG["llm"]["cache_path"] = os.path.join(tempfile.mkdtemp(), "empty.sqlite")
CONFIG["llm"]["max_retries"] = 0

from graphrag.generation import answer       # noqa: E402
from graphrag.retrieval import Retriever     # noqa: E402

corpora = sys.argv[1:] or ["twowiki", "musique_dev", "hotpotqa_dev"]
bad = 0
for corpus in corpora:
    R = Retriever(corpus)
    for system in ("none", "vector", "khop"):
        rows = [json.loads(l) for l in open(ROOT / "outputs/qa" / f"{corpus}_{system}.jsonl", encoding="utf-8")]
        ok = 0
        for r in rows:
            seeds = R._seeds(r["question"]) if system == "khop" else None
            try:
                a = answer(system, r["question"], R, seeds)
                ok += a["answer"] == r["answer"] and a["retrieved"] == r["retrieved"]
            except Exception:
                pass
        bad += len(rows) - ok
        print(f"{corpus:13s} {system:7s} {ok}/{len(rows)} replayed identically", flush=True)
print("ALL OK" if bad == 0 else f"{bad} answers did not replay")
sys.exit(1 if bad else 0)
