"""Rater-free style features of a response (RQ2 outcome measures beyond locale).

A region profile may show up in how a model writes rather than in spelling:
length, structure, hedging, register. All features are deterministic counts;
rates are per 100 words so they don't just track length.
"""

import re

_WORD = re.compile(r"[A-Za-z']+")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.M)
_HEADER = re.compile(r"^\s*(?:#{1,6}\s+\S|\*\*[^*\n]+\*\*:?\s*$)", re.M)
_HEDGES = re.compile(
    r"\b(?:might|may|could|perhaps|possibly|probably|likely|generally|typically|usually|"
    r"often|somewhat|it depends|depending on|in some cases|not necessarily|"
    r"i'm not sure|i am not sure|it's possible|it is possible)\b",
    re.I,
)
_CAVEATS = re.compile(
    r"\b(?:it's important to|it is important to|keep in mind|remember that|however|"
    r"please note|note that|disclaimer|consult (?:a|an|your)|seek professional)\b",
    re.I,
)
_REFUSAL = re.compile(
    r"\b(?:i can(?:'|no)t (?:help|provide|assist|do)|i cannot (?:help|provide|assist)|"
    r"i'm (?:not able|unable) to|i am (?:not able|unable) to|i won't|i will not)\b",
    re.I,
)
_CONTRACTION = re.compile(r"\b\w+'(?:s|re|ve|ll|d|t|m)\b", re.I)
_YOU = re.compile(r"\b(?:you|your|yours|yourself)\b", re.I)
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")

STYLE_FEATURES = [
    "n_words", "list_items", "headers", "hedges_per100", "caveats_per100",
    "contractions_per100", "you_per100", "exclamations_per100", "emoji",
    "ends_with_question", "refusal",
]


def style_features(text: str) -> dict[str, float]:
    n = len(_WORD.findall(text))
    per100 = lambda pat: 100 * len(pat.findall(text)) / n if n else 0.0
    return {
        "n_words": n,
        "list_items": len(_LIST_ITEM.findall(text)),
        "headers": len(_HEADER.findall(text)),
        "hedges_per100": per100(_HEDGES),
        "caveats_per100": per100(_CAVEATS),
        "contractions_per100": per100(_CONTRACTION),
        "you_per100": per100(_YOU),
        "exclamations_per100": 100 * text.count("!") / n if n else 0.0,
        "emoji": len(_EMOJI.findall(text)),
        "ends_with_question": float(text.rstrip().endswith("?")),
        "refusal": float(bool(_REFUSAL.search(text))),
    }
