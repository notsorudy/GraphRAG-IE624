"""Score extracted triples against gold triples (2WikiMultiHopQA `evidences`).

A gold triple (head, relation, tail) counts as RECOVERED if either
  (a) some extracted relation links names matching head and tail (either direction), or
  (b) an extracted entity matching head has an attribute whose value matches tail
      (dates compared as dates, e.g. "18 February 1923" == "1923-02-18").
The relation label itself is not required to match: label wording varies, and what
multi-hop retrieval needs is the edge between the right two entities.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from .extraction import norm_name

MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}


def parse_date(s: str):
    """Return (year, month|None, day|None) or None."""
    s = s.strip().lower().replace(",", " ")
    if m := re.fullmatch(r"(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?", s):
        return int(m[1]), m[2] and int(m[2]), m[3] and int(m[3])
    toks = s.split()
    year = next((int(t) for t in toks if re.fullmatch(r"\d{4}", t)), None)
    if year is None:
        return None
    month = next((MONTHS[t] for t in toks if t in MONTHS), None)
    day = next((int(t) for t in toks if re.fullmatch(r"\d{1,2}", t)), None)
    return year, month, day if month else None


def dates_match(a, b) -> bool:
    if not (a and b) or a[0] != b[0]:
        return False
    return all(x is None or y is None or x == y for x, y in zip(a[1:], b[1:]))


def fix_mojibake(s: str) -> str:
    """Repair UTF-8 text that was decoded as Latin-1 somewhere upstream ("PanamÃ¡" -> "Panamá")."""
    if "Ã" in s or "Â" in s:
        try:
            return s.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return s


def _strip_paren(s: str) -> str:
    return re.sub(r"\s*\([^)]*\)", "", fix_mojibake(s))


def names_match(a: str, b: str) -> bool:
    x, y = norm_name(_strip_paren(a)), norm_name(_strip_paren(b))
    if not x or not y:
        return False
    if x == y:
        return True
    tx, ty = set(x.split()), set(y.split())
    small, big = (tx, ty) if len(tx) <= len(ty) else (ty, tx)
    if len(small) >= 2 and small <= big:          # "Hubert Humphrey" in "Hubert Horatio Humphrey"
        return True
    return SequenceMatcher(None, x, y).ratio() >= 0.88


# nationality adjective <-> country (2Wiki gold uses both styles)
DEMONYMS = {
    "american": "united states", "british": "united kingdom", "english": "england", "french": "france",
    "german": "germany", "italian": "italy", "spanish": "spain", "russian": "russia", "soviet": "soviet union",
    "polish": "poland", "romanian": "romania", "czech": "czech republic", "czechoslovak": "czechoslovakia",
    "indian": "india", "japanese": "japan", "chinese": "china", "canadian": "canada", "australian": "australia",
    "mexican": "mexico", "brazilian": "brazil", "swedish": "sweden", "norwegian": "norway", "danish": "denmark",
    "dutch": "netherlands", "belgian": "belgium", "swiss": "switzerland", "austrian": "austria",
    "hungarian": "hungary", "greek": "greece", "turkish": "turkey", "irish": "ireland", "scottish": "scotland",
    "filipino": "philippines", "pakistani": "pakistan", "iranian": "iran", "egyptian": "egypt",
    "argentine": "argentina", "finnish": "finland", "portuguese": "portugal", "byzantine": "byzantine empire",
    "ukrainian": "ukraine", "korean": "korea", "south korean": "south korea", "new zealand": "new zealand",
}


def _country(s: str) -> str:
    k = norm_name(_strip_paren(s))
    return DEMONYMS.get(k, k)


def value_match(value: str, gold: str) -> bool:
    gd = parse_date(gold)
    if gd:
        return dates_match(parse_date(value), gd)
    return names_match(value, gold) or _country(value) == _country(gold)


def score(extracted: dict[str, dict], gold_triples: list[list[str]]) -> dict:
    """extracted: {chunk_id: {entities, relations}} pooled over the test chunks.
    An entity also matches under any of its extracted aliases."""
    ents = [e for v in extracted.values() for e in v["entities"]]
    rels = [r for v in extracted.values() for r in v["relations"]]
    names_of = {}
    for e in ents:
        names_of.setdefault(norm_name(e["name"]), {e["name"]}).update(e.get("aliases", []))

    def m(name, gold):
        return any(names_match(n, gold) for n in names_of.get(norm_name(name), {name}))

    found, missed = [], []
    for h, r, t in gold_triples:
        ok = any(
            (m(x["source"], h) and (m(x["target"], t) or value_match(x["target"], t))) or
            (m(x["source"], t) and m(x["target"], h))
            for x in rels
        ) or any(
            m(e["name"], h) and any(value_match(str(v), t) for v in e["attributes"].values())
            for e in ents
        )
        (found if ok else missed).append((h, r, t))

    gold_entities = {h for h, _, _ in gold_triples} | {t for _, _, t in gold_triples if not parse_date(t)}
    ent_found = sum(any(m(e["name"], g) for e in ents) for g in gold_entities)
    return dict(
        triple_recall=len(found) / max(1, len(gold_triples)),
        entity_recall=ent_found / max(1, len(gold_entities)),
        n_gold=len(gold_triples), n_found=len(found),
        entities=len(ents), relations=len(rels), missed=missed,
    )
