"""Query rewrite / expansion for UCM policy questions.

Helps dense retrieval surface catalog language that student phrasing misses
(e.g. “thesis vs non-thesis master’s” → “thesis option / non-thesis option”).
"""

from __future__ import annotations

import re
from typing import Iterable

# Compact synonym / policy-phrase expansions keyed by trigger patterns.
# Program-specific rules come first so they win the max_variants budget.
_RULES: list[tuple[re.Pattern[str], list[str]]] = [
    (
        re.compile(
            r"\b(?:computer\s*science|comp\s*sci|\bcs\b)\b.*\b(?:master|masters|master'?s|ms|m\.s\.?|graduate)\b|"
            r"\b(?:master|masters|master'?s|ms|m\.s\.?|graduate)\b.*\b(?:computer\s*science|comp\s*sci|\bcs\b)\b|"
            r"\bcomputer\s*science,\s*ms\b|"
            r"\bms\s+in\s+computer\s*science\b",
            re.IGNORECASE,
        ),
        [
            "Computer Science, MS (53-976) 30 hours Department of Computer Science and Cybersecurity",
            "Master of Science degree in Computer Science admission requirements thesis project",
            "Computer Science MS graduate program semester hours options culminating experience",
        ],
    ),
    (
        re.compile(
            r"\b(thesis|non[-\s]?thesis|non thesis)\b.*\b(master|masters|master'?s|graduate|ms|ma)\b|"
            r"\b(master|masters|master'?s|graduate|ms|ma)\b.*\b(thesis|non[-\s]?thesis)\b|"
            r"\bthesis\b.*\bnon[-\s]?thesis\b|"
            r"\bnon[-\s]?thesis\b.*\bthesis\b",
            re.IGNORECASE,
        ),
        [
            "thesis option versus non-thesis option master's degree",
            "Choose Thesis or Non-Thesis Area master's program options",
            "Policies Applying to Master's Degrees thesis non-thesis culminating experience",
        ],
    ),
    (
        re.compile(
            r"\b(gpa|grade point|good standing|academic standing)\b",
            re.IGNORECASE,
        ),
        [
            "minimum cumulative GPA grade point average academic standing requirements",
            "good academic standing GPA Graduate Undergraduate Catalog",
        ],
    ),
    (
        re.compile(r"\b(probation|academic probation|suspension)\b", re.IGNORECASE),
        [
            "academic probation cumulative GPA below requirements enrollment limits",
            "students placed on academic probation catalog policy",
        ],
    ),
    (
        re.compile(
            r"\b(credit hour|credit hours|full[-\s]?time|part[-\s]?time|course load|overload)\b",
            re.IGNORECASE,
        ),
        [
            "full-time enrollment credit hours fall spring semester",
            "maximum academic load credit hours per semester",
        ],
    ),
    (
        re.compile(r"\b(grade replacement|repeat|retake)\b", re.IGNORECASE),
        [
            "grade replacement policy retake course D or F credit hours",
        ],
    ),
    (
        # Students ask "time limit" / "how long do I have"; the catalog says
        # "Time Limitation" and "eight-year period".
        re.compile(
            r"\b(time\s+limits?\s+(?:for|to|on)\s+(?:finish|complet|my\s+degree|degree|course|the\s+course)\w*|"
            r"how\s+long\s+(?:do|can|will)\s+i\s+have\s+to\s+(?:finish|complete)|"
            r"how\s+many\s+years\s+(?:do|can)\s+i\s+have\s+to\s+(?:finish|complete)|"
            r"years?\s+to\s+(?:finish|complete)\s+(?:my|a|the)\s+(?:degree|master|program)|eight[-\s]year)\b",
            re.IGNORECASE,
        ),
        [
            "Time Limitation courses must be completed during the eight-year period preceding degree completion",
        ],
    ),
    (
        re.compile(r"\b(transfer credit|transfer hours)\b", re.IGNORECASE),
        [
            "transfer credit maximum semester hours graduate undergraduate catalog",
        ],
    ),
]


def _unique(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item.strip())
    return out


def expand_query(query: str, *, max_variants: int = 4) -> list[str]:
    """Return the original query plus up to ``max_variants - 1`` rewrites."""
    q = (query or "").strip()
    if not q:
        return []
    variants = [q]
    for pattern, expansions in _RULES:
        if pattern.search(q):
            variants.extend(expansions)
    # Light normalize: drop conversational wrappers that hurt embeddings.
    cleaned = re.sub(
        r"^(what(?:'s| is| are)|how|can you|please|tell me)\b[\s:,-]*",
        "",
        q,
        flags=re.IGNORECASE,
    ).strip(" ?.")
    if cleaned and cleaned.lower() != q.lower():
        variants.append(cleaned)
    return _unique(variants)[: max(1, max_variants)]


# "graduate" signals graduate level only as a noun/adjective ("graduate student",
# "a graduate", "grad program") - not the verb ("graduate summa cum laude",
# "when can I graduate"), which is usually an undergraduate question.
_GRAD_NOUN = re.compile(
    r"\bgrad(?:uate)?[-\s]+(?:student|students|program|programs|degree|degrees|catalog|"
    r"course|courses|coursework|school|level|credit|credits|hours|assistant|assistants|"
    r"assistantship|assistantships|studies|certificate|certificates|gpa|admission|"
    r"admissions|application|applicant|applicants|council|tuition|faculty|advisor|adviser)\b|"
    r"\b(?:a|as\s+a|i'?m\s+a|am\s+a)\s+grad(?:uate)?\b(?!\s+(?:from|in|with|by|on|early|late))",
    re.IGNORECASE,
)


def _has_word(query: str, term: str) -> bool:
    return re.search(rf"\b{re.escape(term)}\b", query, flags=re.IGNORECASE) is not None


def infer_level_hint(query: str) -> str | None:
    """Suggest undergraduate/graduate when the question implies a level."""
    q = (query or "").lower()
    # Prefer explicit undergraduate before substring traps ("graduate" in "undergraduate").
    ug_cues = (
        "undergraduate",
        "undergrad",
        "bachelor",
        "freshman",
        "sophomore",
        "junior",
        "senior",
    )
    grad_cues = (
        "master",
        "masters",
        "master's",
        "ms",
        "thesis",
        "non-thesis",
        "nonthesis",
        "doctoral",
        "phd",
        "eds",
    )
    has_ug = any(_has_word(q, c) for c in ug_cues)
    has_grad = any(_has_word(q, c) for c in grad_cues) or bool(_GRAD_NOUN.search(q))
    if has_ug and not has_grad:
        return "undergraduate"
    if has_grad and not has_ug:
        return "graduate"
    return None


def lexical_terms(query: str) -> list[str]:
    """Important multi-word / policy terms used for a soft lexical boost."""
    q = (query or "").lower()
    terms: list[str] = []
    multi = [
        "computer science",
        "non-thesis",
        "non thesis",
        "nonthesis",
        "thesis option",
        "academic probation",
        "grade point",
        "credit hour",
        "full-time",
        "full time",
        "good standing",
        "grade replacement",
        "transfer credit",
    ]
    for term in multi:
        if term in q or any(part in q for part in term.split() if len(part) > 4):
            # Keep precise forms that appear in catalogs.
            if term in {"non thesis", "nonthesis"}:
                terms.append("non-thesis")
            elif term == "full time":
                terms.append("full-time")
            else:
                terms.append(term)
    # Always include distinctive single tokens from the question.
    for tok in re.findall(r"[a-z0-9']+", q):
        if tok in {
            "thesis",
            "gpa",
            "probation",
            "suspension",
            "overload",
            "masters",
            "master's",
            "ms",
        }:
            terms.append(tok)
    return _unique(terms)
