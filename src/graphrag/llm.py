"""One entry point for every LLM call in the project: `call(role, messages)`.

What it does for you:
  1. Cache   - every response is stored in SQLite, keyed by (provider, model,
               messages, settings). Re-running a script never pays twice, and a
               run that stopped on a quota error resumes where it left off.
  2. Retry   - rate-limit (429) and server errors are retried with exponential
               backoff, honouring the provider's Retry-After header.
  3. Fallback- if a route keeps failing, the next route listed for that role in
               config.yaml is tried (same model on another provider, ideally).
  4. Provenance - the result says which provider/model actually answered, so
               every triple / answer can record where it came from.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import sqlite3
import threading
import time
from dataclasses import dataclass
from functools import lru_cache

import openai
from openai import OpenAI

from .config import CONFIG, ROOT

log = logging.getLogger("graphrag.llm")

_LLM = CONFIG["llm"]
_RETRYABLE = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    cached: bool
    prompt_tokens: int = 0
    completion_tokens: int = 0


class AllRoutesFailed(RuntimeError):
    """Every provider configured for a role failed (e.g. all daily quotas used up)."""


# ------------------------------------------------------------------ cache
class _Cache:
    def __init__(self, path):
        path = ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS llm (key TEXT PRIMARY KEY, provider TEXT, model TEXT,"
            " response TEXT, prompt_tokens INT, completion_tokens INT, created REAL)"
        )
        self._lock = threading.Lock()
        # read-only replay cache shipped in the repo (question entities + generated answers),
        # so retrieval and QA results reproduce without API keys
        replay = ROOT / _LLM.get("replay_cache_path", "cache/replay_cache.sqlite")
        self._replay = sqlite3.connect(f"file:{replay}?mode=ro", uri=True, check_same_thread=False) \
            if replay.exists() else None

    def get(self, key):
        with self._lock:
            hit = self._db.execute(
                "SELECT response, prompt_tokens, completion_tokens FROM llm WHERE key=?", (key,)
            ).fetchone()
            if hit is None and self._replay is not None:
                hit = self._replay.execute(
                    "SELECT response, prompt_tokens, completion_tokens FROM llm WHERE key=?", (key,)
                ).fetchone()
            return hit

    def put(self, key, provider, model, response, pt, ct):
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO llm VALUES (?,?,?,?,?,?,?)",
                (key, provider, model, response, pt, ct, time.time()),
            )
            self._db.commit()


_cache = _Cache(_LLM["cache_path"])


def _cache_key(provider, model, messages, temperature, max_tokens, json_mode, extra=None):
    blob = json.dumps(
        [provider, model, messages, temperature, max_tokens, json_mode, extra or {}],
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ clients
@lru_cache(maxsize=None)
def client(provider: str) -> OpenAI:
    p = CONFIG["providers"][provider]
    key = os.getenv(p["key_env"], "").strip()
    if not key:
        raise RuntimeError(f"{p['key_env']} is empty - add it to the .env file")
    # max_retries=0: we do our own retry/fallback logic below
    return OpenAI(api_key=key, base_url=p["base_url"], max_retries=0, timeout=120)


def _retry_after(err) -> float | None:
    try:
        return float(err.response.headers.get("retry-after"))
    except Exception:
        return None


def _one_route(provider, model, messages, temperature, max_tokens, json_mode, extra=None):
    kwargs = dict(model=model, messages=messages, temperature=temperature)
    kwargs.update(extra or {})          # per-route settings from config, e.g. reasoning_effort
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(_LLM["max_retries"] + 1):
        try:
            r = client(provider).chat.completions.create(**kwargs)
            u = r.usage
            return (
                r.choices[0].message.content or "",
                getattr(u, "prompt_tokens", 0) or 0,
                getattr(u, "completion_tokens", 0) or 0,
            )
        except _RETRYABLE as e:
            if attempt == _LLM["max_retries"]:
                raise
            wait = _retry_after(e) or min(_LLM["max_backoff_s"], 2 ** attempt + random.random())
            if wait > _LLM["max_backoff_s"]:      # e.g. daily quota: don't sit for hours
                raise
            log.warning("%s/%s: %s - retrying in %.1fs", provider, model, type(e).__name__, wait)
            time.sleep(wait)


# ------------------------------------------------------------------ public API
def call(
    role: str,
    messages: list[dict] | str,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
    json_mode: bool = False,
    use_cache: bool = True,
) -> LLMResult:
    """Run one chat completion for `role` (extraction / generation / summarization)."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if temperature is None:
        temperature = _LLM["temperature"]
    routes = CONFIG["roles"][role]

    extras = [{k: v for k, v in r.items() if k not in ("provider", "model")} for r in routes]
    keys = [
        _cache_key(r["provider"], r["model"], messages, temperature, max_tokens, json_mode, x)
        for r, x in zip(routes, extras)
    ]

    # 1) cache: any route that already answered this exact request
    if use_cache:
        for r, k in zip(routes, keys):
            hit = _cache.get(k)
            if hit:
                return LLMResult(hit[0], r["provider"], r["model"], True, hit[1], hit[2])

    # 2) live calls, in fallback order
    errors = []
    for r, k, x in zip(routes, keys, extras):
        try:
            text, pt, ct = _one_route(
                r["provider"], r["model"], messages, temperature, max_tokens, json_mode, x
            )
        except Exception as e:  # noqa: BLE001 - any failure moves us to the next route
            log.warning("route %s/%s failed: %s", r["provider"], r["model"], e)
            errors.append(f"{r['provider']}/{r['model']}: {type(e).__name__}: {e}")
            continue
        _cache.put(k, r["provider"], r["model"], text, pt, ct)
        return LLMResult(text, r["provider"], r["model"], False, pt, ct)

    raise AllRoutesFailed(f"all routes for role '{role}' failed:\n  " + "\n  ".join(errors))
