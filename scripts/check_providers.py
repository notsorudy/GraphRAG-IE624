"""Step 1 check: are the keys valid, which models does each provider serve,
and does every route in config.yaml actually answer?

Run:  python scripts/check_providers.py
"""
import os
import sys
import time

from graphrag.config import CONFIG
from graphrag.llm import client, call

ok = True

print("\n=== 1. Keys and available models ===")
for name, p in CONFIG["providers"].items():
    if not os.getenv(p["key_env"], "").strip():
        print(f"[MISSING] {name}: {p['key_env']} is empty in .env")
        ok = False
        continue
    try:
        ids = sorted(m.id for m in client(name).models.list())
        chat_like = [i for i in ids if not any(s in i.lower() for s in ("whisper", "tts", "embed", "guard", "imagen", "veo", "aqa"))]
        print(f"[OK] {name}: {len(ids)} models. Chat models: {', '.join(chat_like[:25])}")
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")
        ok = False

print("\n=== 2. Every route in config.yaml ===")
seen = set()
for role, routes in list(CONFIG["roles"].items()):
    for r in routes:
        key = (r["provider"], r["model"])
        if key in seen:
            continue
        seen.add(key)
        # call this one route directly (bypass fallback + cache) to test it
        single = {role: [r]}
        CONFIG["roles"]["_probe"] = single[role]
        t = time.time()
        try:
            # generous max_tokens: reasoning models spend tokens thinking before answering
            res = call("_probe", "Reply with exactly: OK", max_tokens=300, use_cache=False)
            print(f"[OK]   {r['provider']:9s} {r['model']:28s} -> {res.text.strip()!r}  ({time.time()-t:.1f}s)")
        except Exception as e:
            print(f"[FAIL] {r['provider']:9s} {r['model']:28s} -> {str(e).splitlines()[-1][:160]}")
            ok = False

print("\n=== 3. Cache ===")
a = call("generation", "What is 2+2? Answer with one number.", max_tokens=300)
b = call("generation", "What is 2+2? Answer with one number.", max_tokens=300)
print(f"first call cached={a.cached}, second call cached={b.cached} -> {'[OK]' if b.cached else '[FAIL]'}")

print("\nALL GOOD" if ok else "\nSome checks failed - see above.")
sys.exit(0 if ok else 1)
