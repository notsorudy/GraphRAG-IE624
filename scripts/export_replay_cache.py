"""Export the small part of the LLM cache needed to reproduce retrieval + QA without API keys:
question-entity lists and generated answers (not the large extraction outputs, which are
already saved in data/processed/*/extractions.jsonl).

Writes cache/replay_cache.sqlite (committed to the repository).
Run:  python scripts/export_replay_cache.py
"""
import sqlite3

from graphrag.config import CONFIG, ROOT

src = sqlite3.connect(ROOT / CONFIG["llm"]["cache_path"])
out_path = ROOT / CONFIG["llm"]["replay_cache_path"]
out_path.unlink(missing_ok=True)
dst = sqlite3.connect(out_path)
dst.execute("CREATE TABLE llm (key TEXT PRIMARY KEY, provider TEXT, model TEXT,"
            " response TEXT, prompt_tokens INT, completion_tokens INT, created REAL)")
# everything except extraction outputs (those mention "chunks" and are large)
rows = src.execute("SELECT * FROM llm WHERE response NOT LIKE '%\"chunks\"%'").fetchall()
dst.executemany("INSERT INTO llm VALUES (?,?,?,?,?,?,?)", rows)
dst.commit()
dst.execute("VACUUM")
print(f"{len(rows)} responses -> {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")
