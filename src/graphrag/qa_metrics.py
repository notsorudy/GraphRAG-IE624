"""Answer-quality metrics (standard HotpotQA / SQuAD normalisation).

EM  : normalised prediction == normalised gold (any alias)
F1  : token-overlap F1 with the best-matching gold alias
Acc : normalised gold appears inside the normalised prediction (lenient; common for LLM answers)
"""
import re
import string
import unicodedata
from collections import Counter

from .triple_eval import dates_match, fix_mojibake, parse_date


def normalize(s: str) -> str:
    """SQuAD normalisation + accent folding ('Panamá' == 'Panama')."""
    s = fix_mojibake(str(s))
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if not p or not g or same == 0:
        return float(p == g)
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def _same_date(pred: str, gold: str) -> bool:
    """'1810-01-12' == '12 January 1810' (full dates only, so a bare year can't match a day)."""
    p, g = parse_date(pred), parse_date(gold)
    return bool(p and g and p[1] and g[1] and p[2] and g[2] and dates_match(p, g))


def score_answer(pred: str, golds: list[str]) -> dict:
    golds = [g for g in golds if str(g).strip()]
    np_ = normalize(pred)
    em = max(float(np_ == normalize(g) or _same_date(pred, g)) for g in golds)
    return {
        "em": em,
        "f1": max(1.0 if _same_date(pred, g) else f1(pred, g) for g in golds),
        "acc": max(em, max(float(normalize(g) in np_) if normalize(g) else 0.0 for g in golds)),
    }
