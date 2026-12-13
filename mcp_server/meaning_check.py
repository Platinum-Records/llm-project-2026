"""Transparent lexical intent check; this is not an entailment model or judge."""

import re
from typing import TypedDict

from .dialect_lookup import aliases, plain, reviewed_entries

_STOP = set("a ai al ale am ar as au ca care ce cel cea cei cele cu cum da dar de din doar dupa e ei el este eu fi fie fii fost in intre iar la le li lor lui ma mai mi ne o ori pe pentru prin sa se si spre sub te tu un una unde unei unui unui va voi vor despre scrie scrii scrieti fa faci compune genereaza creeaza spune vreau rog poezie populara popular folk rap strofa strofe vers versuri ardeleneasca ardelenesc text rima silabe patru opt doua doi".split())


def content_words(text: str) -> set[str]:
    return {word for word in plain(text).split() if len(word) > 2 and word not in _STOP}


def _stem(word: str) -> str:
    # Small spelling heuristic for inflections, not a Romanian lemmatizer.
    for ending in ("ului", "elor", "urile", "ilor", "ele", "ul", "ua", "ei", "ii", "le", "a", "e"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[:-len(ending)]
    return word


class MeaningResult(TypedDict):
    method: str
    status: str
    coverage: float
    anchors: list[str]
    matched: list[str]
    missing: list[str]
    warnings: list[str]


def meaning_check(request: str, text: str, required_terms: list[str] | None = None) -> MeaningResult:
    """Compare request topic anchors with a draft; flag drift for revision/review.

    Uses words after 'despre', or request content words, and optional required
    concepts. Approved glossary definitions expand regional synonyms. Scores are
    lexical coverage, never semantic confidence. Passing requires every anchor;
    empty/unclear anchors or possible lost negation need review.
    """
    if not request.strip() or not text.strip():
        raise ValueError("Provide both a request and generated text.")
    topic = re.split(r"\bdespre\b", request, maxsplit=1, flags=re.IGNORECASE)[-1]
    topic = re.split(r"\b(?:cu rim[ăa]|[îi]n \d+ versuri)\b", topic, maxsplit=1, flags=re.IGNORECASE)[0]
    anchors = content_words(topic)
    for term in required_terms or []:
        if not content_words(term):
            raise ValueError("Required concepts must contain content words.")
        anchors.update(content_words(term))
    words = content_words(text)
    normalized_text = " " + plain(text) + " "
    for entry in reviewed_entries():
        if any(" " + alias + " " in normalized_text for alias in aliases(entry)):
            # Only the definition contributes synonyms, not provenance or region.
            words.update(content_words(entry["text"].split(":", 1)[-1]))
    stems = {_stem(word) for word in words}
    matched = sorted(word for word in anchors if _stem(word) in stems)
    missing = sorted(anchors - set(matched))
    warnings = []
    if not anchors:
        warnings.append("No clear topic anchors; human review required.")
    if bool({"nu", "fara"} & set(plain(request).split())) != bool({"nu", "fara"} & set(plain(text).split())):
        warnings.append("Possible changed negation; human review required.")
    coverage = len(matched) / len(anchors) if anchors else 0.0
    return {"method": "lexical_anchors_v1", "status": "passed" if anchors and not missing and not warnings else "needs_review",
            "coverage": round(coverage, 4), "anchors": sorted(anchors), "matched": matched,
            "missing": missing, "warnings": warnings}
