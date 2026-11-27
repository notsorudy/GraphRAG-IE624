"""Step 4 - entity & relation extraction with an LLM.

Several chunks are sent per call (batching saves quota). Each chunk is tagged
[C1], [C2], ... in the prompt and the model returns its entities/relations
grouped per tag, so every extracted fact keeps its source chunk (provenance).

Design decisions (README, Step 4):
  * fixed entity types + OTHER
  * relations = snake_case label + one-sentence description, direction source -> target
  * dates / numbers / quantities are entity ATTRIBUTES, never entity nodes
  * optional "gleaning" pass: ask the model what it missed, merge the additions
"""
from __future__ import annotations

import json
import re
import unicodedata

from .config import CONFIG
from .llm import call

XCFG = CONFIG["extraction"]
TYPES = XCFG["entity_types"]

SYSTEM_PROMPT = f"""You build a knowledge graph from text. For EACH chunk, extract:

ENTITIES - real-world things the text says something about.
  - name: the most complete name used in the chunk (e.g. "Hubert Humphrey", not "Humphrey" or "he").
    Resolve pronouns using the chunk title. Keep original spelling and accents.
  - type: one of {", ".join(TYPES)}.
    CREATIVE_WORK = film, book, album, song, TV series, painting, game, paper.
    METHOD = algorithm, technique, model architecture. DATASET = dataset or benchmark.
  - aliases: other names for the SAME entity used in the chunk (nickname, full name, short name,
    name in another language), e.g. ["Livilla"] for "Claudia Livia Julia". Empty list if none.
  - description: one short sentence (max 15 words) about the entity, based only on the chunk.
  - attributes: dates, numbers and other literal values ABOUT this entity, as a flat object with
    snake_case keys, e.g. {{"date_of_birth": "1942-06-26", "date_of_death": "1978-01-13",
    "nationality": "French", "release_year": "1994", "population": "403"}}.
    Always record nationality / country of citizenship when stated (e.g. "a French sailor").
    Dates as YYYY-MM-DD, YYYY-MM or YYYY. NEVER make a date, year or number its own entity.

RELATIONS - facts connecting two extracted entities.
  - source, target: entity names EXACTLY as in your entities list.
  - label: short snake_case verb phrase read as "source <label> target",
    e.g. father_of, directed, born_in, member_of, located_in, award_received, proposed, evaluated_on.
  - description: one short sentence (max 15 words) stating the fact.

Rules: extract only what the chunk states; include every person, place, organisation and work
mentioned with a fact; prefer specific labels; no duplicate relations.

Return ONLY JSON:
{{"chunks": [{{"chunk": "C1", "entities": [...], "relations": [...]}}, ...]}}
with one object per input chunk, in order.

Example input:
[C1] Ed Wood (film)
Ed Wood is a 1994 American biographical film directed by Tim Burton. It stars Johnny Depp as Edward D. Wood Jr., the American filmmaker known as Ed Wood.
Example output:
{{"chunks": [{{"chunk": "C1",
 "entities": [
  {{"name": "Ed Wood (film)", "type": "CREATIVE_WORK", "aliases": [], "description": "1994 American biographical film about Ed Wood.", "attributes": {{"release_year": "1994", "country": "United States"}}}},
  {{"name": "Tim Burton", "type": "PERSON", "aliases": [], "description": "Director of the film Ed Wood.", "attributes": {{}}}},
  {{"name": "Johnny Depp", "type": "PERSON", "aliases": [], "description": "Actor who plays Ed Wood in the film.", "attributes": {{}}}},
  {{"name": "Edward D. Wood Jr.", "type": "PERSON", "aliases": ["Ed Wood"], "description": "American filmmaker who is the film's subject.", "attributes": {{"nationality": "American"}}}}],
 "relations": [
  {{"source": "Tim Burton", "target": "Ed Wood (film)", "label": "directed", "description": "Tim Burton directed the 1994 film Ed Wood."}},
  {{"source": "Johnny Depp", "target": "Ed Wood (film)", "label": "starred_in", "description": "Johnny Depp stars in Ed Wood."}},
  {{"source": "Ed Wood (film)", "target": "Edward D. Wood Jr.", "label": "is_about", "description": "The film is a biography of Ed Wood."}}]}}]}}"""

GLEAN_PROMPT = ("Many entities, attributes and relations were MISSED in the last extraction. "
                "Return ONLY the missing ones, in the same JSON format (same chunk tags). "
                'If nothing is missing for a chunk, give it empty lists.')


def _user_prompt(chunks: list[dict]) -> str:
    return "\n\n".join(f"[C{i}] {c['text']}" for i, c in enumerate(chunks, 1))


# ------------------------------------------------------------------ cleaning
def norm_name(s: str) -> str:
    """Lower-case, accent-free, punctuation-free key used to compare names."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _snake(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _clean_chunk(raw: dict, stats: dict, known: dict | None = None) -> dict:
    """known = entities already extracted for this chunk (first pass), which gleaned
    relations may refer to without repeating them."""
    ents = {}
    if not isinstance(raw, dict):
        stats["malformed"] = stats.get("malformed", 0) + 1
        return {"entities": [], "relations": []}
    for e in raw.get("entities") or []:
        if isinstance(e, str):              # model returned bare names instead of objects
            e = {"name": e}
        if not isinstance(e, dict):
            stats["malformed"] = stats.get("malformed", 0) + 1
            continue
        name = str(e.get("name", "")).strip()
        if not name:
            continue
        typ = str(e.get("type", "OTHER")).upper().replace(" ", "_")
        attrs = e.get("attributes") or {}
        if not isinstance(attrs, dict):
            attrs = {}
        key = norm_name(name)
        if key in ents:  # same entity twice in one chunk: merge attributes
            ents[key]["attributes"].update({_snake(k): str(v) for k, v in attrs.items()})
            continue
        aliases = e.get("aliases") or []
        aliases = [str(a).strip() for a in aliases if isinstance(a, (str, int)) and str(a).strip()
                   and norm_name(str(a)) != key] if isinstance(aliases, list) else []
        ents[key] = {
            "name": name,
            "type": typ if typ in TYPES else "OTHER",
            "aliases": aliases,
            "description": str(e.get("description", "")).strip(),
            "attributes": {_snake(k): str(v) for k, v in attrs.items() if v not in (None, "")},
        }

    lookup = {**{norm_name(e["name"]): e for e in (known or {}).get("entities", [])}, **ents}
    rels, seen = [], set()
    for r in raw.get("relations") or []:
        if not isinstance(r, dict):
            stats["malformed"] = stats.get("malformed", 0) + 1
            continue
        s, t = norm_name(str(r.get("source", ""))), norm_name(str(r.get("target", "")))
        label = _snake(str(r.get("label", "")))
        if not (s and t and label) or s == t:
            continue
        if s not in lookup or t not in lookup:
            stats["dangling"] += 1            # relation to an entity that was not listed
            continue
        k = (s, label, t)
        if k in seen:
            continue
        seen.add(k)
        rels.append({"source": lookup[s]["name"], "target": lookup[t]["name"], "label": label,
                     "description": str(r.get("description", "")).strip()})
    stats["relations"] += len(rels)
    return {"entities": list(ents.values()), "relations": rels}


def _parse(text: str, chunks: list[dict], stats: dict, known: dict | None = None) -> dict[str, dict]:
    try:
        data = json.loads(text)
        items = data.get("chunks", []) if isinstance(data, dict) else []
        items = [x for x in items if isinstance(x, dict)]
    except json.JSONDecodeError:
        stats["bad_json"] += 1
        return {}
    out = {}
    for i, c in enumerate(chunks, 1):
        tag = f"C{i}"
        raw = next((x for x in items if str(x.get("chunk", "")).strip("[] ") == tag), None)
        if raw is None and len(items) == len(chunks):
            raw = items[i - 1]            # model dropped the tags but kept the order
        if raw is None:
            stats["missing_chunks"] += 1
            continue
        out[c["chunk_id"]] = _clean_chunk(raw, stats, (known or {}).get(c["chunk_id"]))
    return out


def _merge(a: dict, b: dict) -> dict:
    ents = {norm_name(e["name"]): e for e in a["entities"]}
    for e in b["entities"]:
        k = norm_name(e["name"])
        if k in ents:
            ents[k]["attributes"] = {**e["attributes"], **ents[k]["attributes"]}
        else:
            ents[k] = e
    seen = {(norm_name(r["source"]), r["label"], norm_name(r["target"])) for r in a["relations"]}
    rels = list(a["relations"])
    for r in b["relations"]:
        k = (norm_name(r["source"]), r["label"], norm_name(r["target"]))
        if k not in seen:
            seen.add(k)
            rels.append(r)
    return {"entities": list(ents.values()), "relations": rels}


# ------------------------------------------------------------------ public API
def extract_batch(chunks: list[dict], glean: bool | None = None, stats: dict | None = None,
                  max_tokens: int | None = None) -> dict[str, dict]:
    """Extract from a batch of chunks. Returns {chunk_id: {entities, relations, provider, model}}."""
    glean = XCFG["glean"] if glean is None else glean
    max_tokens = max_tokens or XCFG["max_tokens"]
    stats = stats if stats is not None else new_stats()

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user_prompt(chunks)}]
    res = call("extraction", messages, json_mode=True, max_tokens=max_tokens)
    stats["calls"] += 1
    stats["cached_calls"] += res.cached
    stats["prompt_tokens"] += res.prompt_tokens
    stats["completion_tokens"] += res.completion_tokens
    out = _parse(res.text, chunks, stats)

    if glean:
        messages += [{"role": "assistant", "content": res.text},
                     {"role": "user", "content": GLEAN_PROMPT}]
        res2 = call("extraction", messages, json_mode=True, max_tokens=max_tokens)
        stats["calls"] += 1
        stats["cached_calls"] += res2.cached
        stats["prompt_tokens"] += res2.prompt_tokens
        stats["completion_tokens"] += res2.completion_tokens
        extra = _parse(res2.text, chunks, stats, known=out)
        for cid, add in extra.items():
            out[cid] = _merge(out[cid], add) if cid in out else add

    for v in out.values():
        v["provider"], v["model"] = res.provider, res.model
    return out


def new_stats() -> dict:
    return dict(calls=0, cached_calls=0, prompt_tokens=0, completion_tokens=0,
                relations=0, dangling=0, bad_json=0, missing_chunks=0, malformed=0)


def batched(items: list, n: int):
    for i in range(0, len(items), n):
        yield items[i:i + n]
