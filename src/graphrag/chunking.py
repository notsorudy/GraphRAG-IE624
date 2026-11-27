"""Step 3 - document-aware chunking.

Each document (a Wikipedia paragraph or an arXiv abstract) becomes ONE chunk,
with its title prepended so that pronouns ("He was born in ...") have a subject.
Only documents longer than `max_tokens` are split, at sentence boundaries, with
`overlap_sentences` sentences repeated between consecutive pieces; every piece
gets the title again.

Chunk record:
  {chunk_id, doc_id, source, title, text, n_tokens, piece, n_pieces}
  text     = "<title>\\n<body>" (what is embedded and sent to the extractor)
  chunk_id = "<doc_id>#<piece>"
"""
from __future__ import annotations

import re
from functools import lru_cache

import tiktoken

from .config import CONFIG

CCFG = CONFIG["chunking"]


@lru_cache(maxsize=1)
def _enc():
    return tiktoken.get_encoding(CCFG["tokenizer"])


def count_tokens(text: str) -> int:
    return len(_enc().encode(text))


# Sentence splitter: break after . ! ? followed by space + capital/digit/quote,
# but not after common abbreviations or single-letter initials ("J. R. R.", "U.S.").
# (each lookbehind includes the period, because the split point is just after it)
_ABBREV = "".join(
    rf"(?<!\b{a}\.)" for a in
    ["Mr", "Mrs", "Ms", "Dr", "St", "Jr", "Sr", "vs", "No", "Co", "Inc", "Ltd", r"e\.g", r"i\.e", "[A-Z]"]
)
_SENT_END = re.compile(r"(?<=[.!?])" + _ABBREV + r"\s+(?=[A-Z0-9\"'“(\[])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_END.split(text) if s.strip()]


def _hard_split(sentence: str, budget: int) -> list[str]:
    """Last resort for a single sentence longer than the budget: cut by tokens."""
    ids = _enc().encode(sentence)
    return [_enc().decode(ids[i:i + budget]) for i in range(0, len(ids), budget)]


def chunk_document(doc: dict, max_tokens: int | None = None,
                   overlap: int | None = None, prepend_title: bool | None = None) -> list[dict]:
    max_tokens = max_tokens or CCFG["max_tokens"]
    overlap = CCFG["overlap_sentences"] if overlap is None else overlap
    prepend_title = CCFG["prepend_title"] if prepend_title is None else prepend_title

    title, body = doc.get("title", "").strip(), doc["text"].strip()
    prefix = f"{title}\n" if (prepend_title and title) else ""
    budget = max_tokens - count_tokens(prefix)

    if count_tokens(body) <= budget:
        pieces = [body]
    else:
        sents = []
        for s in split_sentences(body):
            sents += _hard_split(s, budget) if count_tokens(s) > budget else [s]
        pieces, cur = [], []
        for s in sents:
            if cur and count_tokens(" ".join(cur + [s])) > budget:
                pieces.append(" ".join(cur))
                cur = cur[-overlap:] if overlap else []
                # drop overlap if it alone would overflow with the next sentence
                if cur and count_tokens(" ".join(cur + [s])) > budget:
                    cur = []
            cur.append(s)
        if cur:
            pieces.append(" ".join(cur))

    out = []
    for i, p in enumerate(pieces):
        text = prefix + p
        out.append({
            "chunk_id": f"{doc['doc_id']}#{i}",
            "doc_id": doc["doc_id"],
            "source": doc.get("source", ""),
            "title": title,
            "text": text,
            "n_tokens": count_tokens(text),
            "piece": i,
            "n_pieces": len(pieces),
        })
    return out
