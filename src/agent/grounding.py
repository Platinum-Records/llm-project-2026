"""Conservative grounding of explicit dialect-definition claims.

Only contiguous definition excerpts are automatically supported. Creative use
of a word is not a factual definition. Unsupported paraphrases require review.
"""

import re

from mcp_server.dialect_lookup import plain

_CLAIM = re.compile(
    r"[„\"«]?([\wăâîșțşţ]+(?:[ -][\wăâîșțşţ]+){0,4})[”\"»]?\s+"
    r"(?:înseamnă|inseamna|se traduce prin|are sensul de|se referă la|se refera la|means)\s+([^\n.!?;]+)", re.IGNORECASE,
)
_QUOTED_CLAIM = re.compile(
    r'[„"«]([^”"»\n]+)[”"»]\s+(?:este|e|reprezintă|reprezinta)\s+([^\n.!?;]+)', re.IGNORECASE,
)


def definition_claims(text: str) -> list[dict]:
    claims = []
    for pattern in (_CLAIM, _QUOTED_CLAIM):
        for match in pattern.finditer(text):
            term = re.sub(r"^(?:cuvântul|cuvantul|regionalismul|termenul)\s+", "", match[1], flags=re.IGNORECASE)
            claims.append({"term": term.strip(), "definition": match[2].strip(' „”"«»')})
    return claims


def supports_definition(definition: str, entries: list[dict]) -> list[str]:
    claim = plain(definition)
    if not claim or re.search(r"\d", definition):
        return []
    return [entry["id"] for entry in entries if
            " " + claim + " " in " " + plain(entry["text"].split(":", 1)[-1]) + " "]
