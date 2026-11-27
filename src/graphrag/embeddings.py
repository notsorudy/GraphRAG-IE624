"""Text embeddings, cached in SQLite.

embed(texts, query=False) -> float32 array (n, dim), L2-normalised (cosine = dot product).

provider: local  -> sentence-transformers model on this machine (default: BAAI/bge-base-en-v1.5).
                    BGE expects an instruction prefix on QUERIES (not on passages).
provider: gemini -> Gemini embedding API. Not used: the free tier capped out at ~1,000 texts/day.
"""
from __future__ import annotations

import hashlib
import logging
import sqlite3
import time
from functools import lru_cache

import numpy as np

from .config import CONFIG, ROOT

ECFG = CONFIG["embeddings"]
log = logging.getLogger("graphrag.embeddings")

_path = ROOT / ECFG["cache_path"]
_path.parent.mkdir(parents=True, exist_ok=True)
_db = sqlite3.connect(_path, check_same_thread=False)
_db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")


def _key(text: str) -> str:
    return hashlib.sha256(f"{ECFG['provider']}|{ECFG['model']}|{ECFG.get('dimensions')}|{text}"
                          .encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _local_model():
    from sentence_transformers import SentenceTransformer   # heavy import: only when needed
    return SentenceTransformer(ECFG["model"], device=ECFG.get("device", "cpu"))


def _encode_local(batch: list[str]) -> np.ndarray:
    return _local_model().encode(batch, batch_size=32, normalize_embeddings=True, convert_to_numpy=True)


def _encode_gemini(batch: list[str]) -> np.ndarray:
    import openai
    from .llm import client
    kwargs = dict(model=ECFG["model"], input=batch)
    if ECFG.get("dimensions"):
        kwargs["dimensions"] = ECFG["dimensions"]
    for attempt in range(6):
        try:
            r = client("gemini").embeddings.create(**kwargs)
            v = np.asarray([d.embedding for d in r.data], dtype=np.float32)
            return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
        except openai.RateLimitError:
            time.sleep(min(90, 5 * 2 ** attempt))
    raise RuntimeError("Gemini embedding API kept failing (daily cap?)")


def embed(texts: list[str], query: bool = False, show_progress: bool = False) -> np.ndarray:
    """Embed passages (default) or search queries (query=True adds the model's query prefix)."""
    prefix = ECFG.get("query_prefix", "") if query else ""
    texts = [prefix + t for t in texts]
    keys = [_key(t) for t in texts]
    found = {}
    for i in range(0, len(keys), 500):
        part = keys[i:i + 500]
        q = f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(part))})"
        found.update({k: np.frombuffer(v, dtype=np.float32) for k, v in _db.execute(q, part)})

    todo = list(dict.fromkeys(t for t, k in zip(texts, keys) if k not in found))
    enc = _encode_local if ECFG["provider"] == "local" else _encode_gemini
    bs = 256 if ECFG["provider"] == "local" else ECFG["batch_size"]
    for i in range(0, len(todo), bs):
        batch = todo[i:i + bs]
        vecs = enc(batch).astype(np.float32)
        rows = [(_key(t), v.tobytes()) for t, v in zip(batch, vecs)]
        _db.executemany("INSERT OR REPLACE INTO emb VALUES (?,?)", rows)
        _db.commit()
        found.update({k: v for (k, _), v in zip(rows, vecs)})
        if show_progress:
            print(f"    embedded {min(i + bs, len(todo))}/{len(todo)} new texts", flush=True)
    dim = next(iter(found.values())).shape[0] if found else 768
    return np.stack([found[k] for k in keys]) if keys else np.zeros((0, dim), np.float32)
