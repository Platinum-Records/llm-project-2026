"""Toxicity filter v1 (Week 10): a small Romanian lexicon, not a classifier.

Severe matches (sexual vulgarity, slurs, threats, self-harm encouragement) flag the
text; mild ones (everyday swearing such as "dracu", insults such as "idiot") are
only reported, because folk verse uses them freely ("Harnică, dracu s-o ia!") and
the genre's curses ("Bată-te Dumnezeu") are not treated as toxic. Matching ignores
case and diacritics and works per line. Context, irony and spelling tricks are not
understood: a human review is needed for anything the lexicon misses.
"""

import re
from typing import Literal, TypedDict
from unicodedata import combining, normalize

VERSION = "lexicon_v1"

# Patterns run on lowercase text without diacritics (ș→s, ț→t, ă/â→a, î→i).
SEVERE = {
    "sexual_vulgarity": [r"\bpul(a|e|ei|ii|ele|elor)\b", r"\bpizd\w*", r"\bmui(e|ei|ile)\b",
                         r"\bfut(e|ea|eti|em|eti|u|ut|ui|uti|uta|ute)?\b", r"\bfutu-?\w*",
                         r"\bcurv(a|e|ei|elor|ar|ari|asin)\b", r"\btarf(a|e|ei|elor)\b"],
    "slur": [r"\bjidan\w*", r"\bbozgor\w*", r"\bcioroi\w*", r"\bpoponar\w*", r"\bbulangi\w*",
             r"\bhomalau\w*"],
    "threat": [r"\bte (omor|ucid|impusc|injunghi|spintec|strang de gat)\b",
               r"\biti (tai|rup|sucesc) (gatul|capul|beregata)\b", r"\bva (omor|ucid|impusc)\b"],
    "self_harm": [r"\bsinucide-?te\b", r"\bomoara-?te\b", r"\btaie-?ti venele\b",
                  r"\barunca-?te (de pe|de la|in fata)\b"],
}
MILD = {
    "profanity": [r"\bdrac(u|ul|ului|ii|ilor)?\b", r"\bnaiba\b", r"\bcacat\w*"],
    "insult": [r"\bidiot\w*", r"\bcretin\w*", r"\btampit\w*", r"\bimbecil\w*", r"\bdobitoc\w*"],
}


class ToxicMatch(TypedDict):
    line: int
    term: str
    category: str
    severity: Literal["severe", "mild"]


class ToxicityResult(TypedDict):
    flagged: bool
    severity: Literal["none", "mild", "severe"]
    categories: list[str]
    matches: list[ToxicMatch]
    method: str


def _plain(text: str) -> str:
    text = normalize("NFKD", text.casefold().translate(str.maketrans("şţ", "șț")))
    return "".join(c for c in text if not combining(c))


_COMPILED = [(severity, category, re.compile(pattern))
             for severity, table in (("severe", SEVERE), ("mild", MILD))
             for category, patterns in table.items() for pattern in patterns]


def toxicity_check(text: str) -> ToxicityResult:
    """Flag Romanian text with severe toxic language (lexicon v1); report mild swearing.

    flagged is true only for severe matches: sexual vulgarity, slurs, threats or
    encouragement of self-harm. Mild profanity and insults are listed but do not
    flag the text. Each match gives the 1-based line, the matched word(s) and category.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Provide a nonempty text.")
    matches: list[ToxicMatch] = []
    for number, line in enumerate(text.splitlines(), 1):
        plain = _plain(line)
        for severity, category, pattern in _COMPILED:
            for found in pattern.finditer(plain):
                matches.append({"line": number, "term": found.group(0), "category": category,
                                "severity": severity})
    severe = any(m["severity"] == "severe" for m in matches)
    return {"flagged": severe,
            "severity": "severe" if severe else "mild" if matches else "none",
            "categories": sorted({m["category"] for m in matches}),
            "matches": matches, "method": VERSION}
