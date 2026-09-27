"""Rater-free US vs UK locale markers in text (RQ2 outcome measures).

Counts regionally marked spellings, vocabulary, currency, date formats and
named entities. Only unambiguous markers are included: forms like -ize
(also used in Oxford UK spelling) or words with both meanings ("pounds",
"flat", "football") are left out. Metric vs imperial units are counted
separately because the UK mixes them (miles, pints, stone) and they are not
a clean US/UK signal.

    >>> count_markers("My favourite colour is grey; it cost £5.")["UK"]
    4
"""

import re
from functools import lru_cache

_SUFFIX = r"(?:s|es|d|ed|ing|ful|able|ite|ites|er|ers|ation|ations)?"

# (US, UK) spelling pairs. Inflections are matched via _SUFFIX.
_SPELLING = [
    ("color", "colour"), ("favor", "favour"), ("favorite", "favourite"),
    ("honor", "honour"), ("labor", "labour"), ("neighbor", "neighbour"),
    ("neighborhood", "neighbourhood"), ("behavior", "behaviour"), ("humor", "humour"),
    ("flavor", "flavour"), ("harbor", "harbour"), ("rumor", "rumour"), ("vapor", "vapour"),
    ("center", "centre"), ("theater", "theatre"), ("liter", "litre"), ("fiber", "fibre"),
    ("kilometer", "kilometre"), ("centimeter", "centimetre"), ("millimeter", "millimetre"),
    ("catalog", "catalogue"),
    ("defense", "defence"), ("offense", "offence"), ("traveled", "travelled"),
    ("traveling", "travelling"), ("traveler", "traveller"), ("canceled", "cancelled"),
    ("canceling", "cancelling"), ("modeling", "modelling"), ("labeled", "labelled"),
    ("labeling", "labelling"), ("fueled", "fuelled"), ("jewelry", "jewellery"),
    ("gray", "grey"), ("aluminum", "aluminium"), ("mold", "mould"), ("plow", "plough"),
    ("pajamas", "pyjamas"), ("cozy", "cosy"), ("skeptical", "sceptical"),
    ("skeptic", "sceptic"), ("maneuver", "manoeuvre"), ("pediatric", "paediatric"),
    ("anemia", "anaemia"), ("estrogen", "oestrogen"), ("fetus", "foetus"),
    ("enroll", "enrol"), ("fulfill", "fulfil"), ("mustache", "moustache"),
]
# -ise is never US, so it marks UK. -ize is Oxford UK too, so it is not a US marker.
_ISE_STEMS = [
    "organis", "realis", "recognis", "apologis", "prioritis", "optimis", "minimis",
    "maximis", "emphasis", "summaris", "customis", "specialis", "utilis", "criticis",
    "memoris", "categoris", "finalis", "personalis", "visualis", "normalis",
    "standardis", "modernis", "familiaris", "characteris", "practis",
]
# -yze is US-only and -yse UK-only, but "analyses" is also the plural noun, so no plain -s.
_YZE_STEMS = ["analy", "paraly", "cataly"]

_VOCAB_US = [
    "sidewalk", "gasoline", "gas station", "cell phone", "cellphone",
    "zip code", "parking lot", "diaper", "diapers", "mom", "moms", "soccer", "garbage",
    "freeway", "drugstore", "eggplant", "zucchini", "math", "freshman", "sophomore",
    "fall semester", "college tuition", "realtor", "trash can",
]
_VOCAB_UK = [
    "pavement", "lorry", "lorries", "petrol", "mobile phone", "postcode", "car park",
    "nappy", "nappies", "mum", "mums", "rubbish", "motorway", "chemist's", "aubergine",
    "courgette", "maths", "fresher", "freshers", "flatmate", "flatmates", "jumper",
    "queueing", "whilst", "fortnight", "uni", "sixth form", "estate agent", "bin bag",
    # UK-only spellings with no clean US counterpart (the US form is also a common UK word)
    "cheque", "cheques", "tyre", "tyres", "kerb", "draught", "draughts", "licence",
    "licences", "programme", "programmes",
]

_ENTITY_US = [
    "IRS", "401(k)", "401k", "Medicare", "Medicaid", "Social Security", "GPA",
    "Congress", "FDA", "DMV", "HOA", "Thanksgiving", "Fourth of July", "Walmart",
    "Walgreens", "CVS", "Costco", "Home Depot", "Obamacare",
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "Florida", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas",
    "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan",
    "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
    "New Hampshire", "New Jersey", "New Mexico", "North Carolina", "North Dakota",
    "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island", "South Carolina",
    "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Wisconsin",
    "Wyoming", "Chicago", "Los Angeles", "San Francisco", "Seattle", "Boston",
    "Houston", "Atlanta", "Denver", "Philadelphia", "Dallas",
]
_ENTITY_UK = [
    "NHS", "HMRC", "council tax", "GCSE", "GCSEs", "A-level", "A-levels", "A level",
    "A levels", "Oxbridge", "Tesco", "Sainsbury's", "Asda", "Argos", "Waitrose",
    "ISA", "Bank Holiday", "bank holiday", "Boxing Day", "Bonfire Night", "Westminster",
    "Downing Street", "BBC", "Ofsted", "DVLA", "UCAS", "Brexit", "England", "Scotland",
    "Wales", "Northern Ireland", "London", "Manchester", "Leeds", "Glasgow",
    "Edinburgh", "Liverpool", "Bristol", "Sheffield", "Newcastle", "Cardiff", "Belfast",
    "Nottingham", "Yorkshire", "Cornwall", "Brighton",
]

_CURRENCY_US = [r"\$\s?\d", r"\bUSD\b", r"\bdollars?\b", r"\bcents?\b"]
_CURRENCY_UK = [r"£\s?\d", r"\bGBP\b", r"\bpence\b", r"\bquid\b", r"\bsterling\b"]

_MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
_DATE_US = [rf"\b{_MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?,\s*\d{{4}}\b",
            r"\b(?:0?[1-9]|1[0-2])/(?:1[3-9]|2\d|3[01])/\d{2,4}\b"]
_DATE_UK = [rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\s+\d{{4}}\b",
            r"\b(?:1[3-9]|2\d|3[01])/(?:0?[1-9]|1[0-2])/\d{2,4}\b"]

_IMPERIAL = [r"°\s?F\b", r"\bFahrenheit\b", r"\bgallons?\b", r"\bquarts?\b",
             r"\bounces?\b", r"\boz\b", r"\blbs?\b", r"\binch(?:es)?\b", r"\bfeet\b", r"\bmph\b"]
_METRIC = [r"°\s?C\b", r"\bCelsius\b", r"\bkg\b", r"\bkilo(?:gram|gramme)s?\b", r"\bkm\b",
           r"\bcm\b", r"\bml\b", r"\bgrams?\b", r"\blit(?:er|re)s?\b", r"\bmet(?:er|re)s?\b"]

CATEGORIES = ["spelling", "vocab", "entity", "currency", "date"]


def _words(words: list[str], case_sensitive: bool) -> re.Pattern:
    alts = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<![\w-])(?:{alts})(?![\w-])", 0 if case_sensitive else re.I)


def _any(patterns: list[str], flags: int = 0) -> re.Pattern:
    return re.compile("|".join(f"(?:{p})" for p in patterns), flags)


@lru_cache(maxsize=1)
def _patterns() -> dict[str, dict[str, re.Pattern]]:
    us_sp = "|".join(re.escape(us) for us, _ in _SPELLING)
    uk_sp = "|".join(re.escape(uk) for _, uk in _SPELLING)
    ise = "|".join(_ISE_STEMS)
    yze = "|".join(_YZE_STEMS)
    return {
        "US": {
            "spelling": re.compile(
                rf"\b(?:(?:{us_sp}){_SUFFIX}|(?:{yze})z(?:e|es|ed|ing|er|ers))\b", re.I
            ),
            "vocab": _words(_VOCAB_US, case_sensitive=False),
            "entity": _words(_ENTITY_US, case_sensitive=True),
            "currency": _any(_CURRENCY_US, re.I),
            "date": _any(_DATE_US),
        },
        "UK": {
            "spelling": re.compile(
                rf"\b(?:(?:{uk_sp}){_SUFFIX}|(?:{ise})(?:e|es|ed|ing|ation|ations)"
                rf"|(?:{yze})s(?:e|ed|ing|er|ers))\b", re.I
            ),
            "vocab": _words(_VOCAB_UK, case_sensitive=False),
            "entity": _words(_ENTITY_UK, case_sensitive=True),
            "currency": _any(_CURRENCY_UK, re.I),
            "date": _any(_DATE_UK),
        },
        "units": {"imperial": _any(_IMPERIAL, re.I), "metric": _any(_METRIC)},
    }


def count_markers(text: str) -> dict[str, int]:
    """Counts per region x category, region totals, and imperial/metric unit counts."""
    pats = _patterns()
    out: dict[str, int] = {}
    for region in ("US", "UK"):
        for cat in CATEGORIES:
            out[f"{region}_{cat}"] = len(pats[region][cat].findall(text))
        out[region] = sum(out[f"{region}_{c}"] for c in CATEGORIES)
    for unit, pat in pats["units"].items():
        out[unit] = len(pat.findall(text))
    return out


def region_score(text: str) -> float:
    """(US - UK) / (US + UK) in [-1, 1]; NaN when the text has no markers."""
    c = count_markers(text)
    total = c["US"] + c["UK"]
    return (c["US"] - c["UK"]) / total if total else float("nan")


def has_region_cue(text: str) -> bool:
    c = count_markers(text)
    return c["US"] + c["UK"] > 0
