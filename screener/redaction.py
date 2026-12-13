"""Step 2: remove identity details before anything is scored.

Design choices (each one is deliberate and testable):

* Redaction works line by line and never adds or removes lines, so line IDs
  from parsing stay valid and evidence can still be cited.
* Each removed span becomes a typed placeholder such as [EMAIL] or [COLLEGE],
  so a reader of the evidence table can see *that* something was removed.
* Gendered words become neutral words ("she" -> "they") rather than
  placeholders, so sentences stay readable for the judge.
* Names are found in the resume header (first lines, "Name:" labels, spaCy
  PERSON entities near the top) and then every token of that name is removed
  everywhere. Running spaCy PERSON over the whole resume was rejected because
  the small model tags tools such as "Django" or "Jenkins" as people.
* Colleges are found with a curated list plus patterns like
  "University of X" and "X Institute of Technology". spaCy ORG was rejected
  because it would also remove employers, which the judge needs.
* Degree and field ("B.Tech in Computer Science") are kept on purpose.

Redaction is best effort; the README lists what it can miss.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from screener.schemas import ResumeLine

# --- Patterns -----------------------------------------------------------------

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
# Bare domains such as github.com/user. TLDs are matched in lowercase only so
# that technologies like "ASP.NET" are not mistaken for links.
BARE_DOMAIN = re.compile(r"\b[\w-]+\.(?:com|in|io|dev|me|org|net|ai|co)(?:/[^\s|,;]*)?(?![\w.])")
# Candidate phone: a run of digits and separators. Kept only if it holds 10-13
# digits, which keeps date ranges like "2019 - 2023" safe.
PHONE_CANDIDATE = re.compile(r"\+?\(?\d[\d\s().-]{8,}\d")

LABELLED_FIELDS = {
    "DOB": re.compile(r"\b(?:date\s+of\s+birth|d\.?o\.?b\.?|born(?:\s+on)?)\s*[:\-]?\s*[^|\n]+", re.IGNORECASE),
    "AGE": re.compile(r"\bage\s*[:\-]\s*\d{1,2}\b", re.IGNORECASE),
    "GENDER": re.compile(r"\b(?:gender|sex)\s*[:\-]\s*\w+", re.IGNORECASE),
    "PERSONAL": re.compile(
        r"\b(?:marital\s+status|nationality|religion|father'?s\s+name|mother'?s\s+name)\s*[:\-]\s*[^|\n]+",
        re.IGNORECASE,
    ),
    "ADDRESS": re.compile(r"\b(?:address|residence)\s*[:\-]\s*[^|\n]+", re.IGNORECASE),
}

STREET = re.compile(
    r"\b\d+[\w/-]*,?\s+(?:[A-Z][\w.]*\s+){0,4}"
    r"(?:Street|St\.?|Road|Rd\.?|Avenue|Ave\.?|Lane|Ln\.?|Nagar|Colony|Sector|Block|Apartments?|Apt\.?)\b[^|\n]*"
)
CITY_STATE = re.compile(
    r"[A-Z][A-Za-z.]*(?:\s[A-Z][A-Za-z.]*)*(?:,\s*[A-Z][A-Za-z.]*(?:\s[A-Z][A-Za-z.]*)*){1,2}"
    r"(?:\s*[-,]?\s*(?:\d{6}|\d{5}(?:-\d{4})?))?"
)
PIN_OR_ZIP =re.compile(r"\b\d{6}\b|\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")

_CAP = r"[A-Z][A-Za-z.&'\-]*"
COLLEGE_PATTERNS = [
    # "Vellore Institute of Technology", "University of Mumbai", "St. Xavier's College"
    re.compile(
        rf"(?:(?:{_CAP}|the)\s+){{0,5}}(?:University|Institute|College|Polytechnic|Academy)\b"
        rf"(?:\s+(?:of|for)\s+{_CAP}(?:\s+(?:{_CAP}|and|&)){{0,4}})?"
        # campus suffix: "University of Texas at Austin"
        rf"(?:\s+at\s+{_CAP}(?:\s+{_CAP})?)?"
    ),
    re.compile(rf"(?:{_CAP}\s+){{1,4}}(?:High|Public|Secondary|Senior\s+Secondary)\s+School\b"),
]

# Neutral replacements. "her" is either possessive ("her team" -> "their") or an
# object ("ask her" -> "them"), so it is resolved from the part-of-speech tag.
# Without that, "ask him" and "ask her" redacted differently and leaked gender.
GENDERED = {
    "he": "they", "she": "they", "him": "them", "his": "their", "her": "their",
    "hers": "theirs", "himself": "themself", "herself": "themself",
    "man": "person", "woman": "person", "men": "people", "women": "people",
    "male": "[GENDER]", "female": "[GENDER]",
    "boy": "student", "girl": "student", "boys": "students", "girls": "students",
    "brother": "sibling", "sister": "sibling", "fraternity": "society", "sorority": "society",
    "chairman": "chair", "chairwoman": "chair", "chairperson": "chair",
    "salesman": "salesperson", "saleswoman": "salesperson",
}
GENDERED_RE = re.compile(r"\b(" + "|".join(GENDERED) + r")\b", re.IGNORECASE)
# Titles are case-sensitive and must precede a capitalised word or placeholder,
# so the degree "MS in Computer Science" is not touched.
TITLE_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Miss)\.?\s+(?=[A-Z\[])")

HEADER_LINES = 4  # how far from the top we look for the candidate's name
NOT_A_NAME = {
    "resume", "curriculum", "vitae", "cv", "profile", "summary", "contact",
    "software", "engineer", "developer", "data", "scientist", "analyst", "student",
    "intern", "manager", "designer", "backend", "frontend", "full", "stack", "machine", "learning",
}


@lru_cache
def _college_list_re() -> re.Pattern[str]:
    path = Path(__file__).with_name("colleges.txt")
    names = [
        ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")
    ]
    names.sort(key=len, reverse=True)  # longest first, so "BITS Pilani" wins over "BITS"
    return re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b(?:\s*,?\s*[A-Z][a-z]+)?")


@lru_cache
def _nlp():
    import spacy

    return spacy.load("en_core_web_sm", disable=["lemmatizer"])


# --- Result type --------------------------------------------------------------


@dataclass
class RedactionResult:
    lines: list[ResumeLine]
    counts: Counter = field(default_factory=Counter)
    name_tokens: list[str] = field(default_factory=list)


# --- Helpers ------------------------------------------------------------------


def _sub(pattern: re.Pattern[str], placeholder: str, text: str, counts: Counter, key: str) -> str:
    new, n = pattern.subn(placeholder, text)
    counts[key] += n
    return new


def _redact_phones(text: str, counts: Counter) -> str:
    def repl(m: re.Match[str]) -> str:
        digits = sum(ch.isdigit() for ch in m.group())
        if 10 <= digits <= 13:
            counts["PHONE"] += 1
            return "[PHONE]"
        return m.group()

    return PHONE_CANDIDATE.sub(repl, text)


def _looks_like_name(line: str) -> bool:
    tokens = line.replace(",", " ").split()
    if not 2 <= len(tokens) <= 4:
        return False
    if any(t.lower().strip(".") in NOT_A_NAME for t in tokens):
        return False
    return all(re.fullmatch(r"[A-Z][A-Za-z.'\-]*", t) for t in tokens)


def find_name_tokens(lines: list[ResumeLine]) -> list[str]:
    """Find the candidate's name near the top of the resume."""
    found: set[str] = set()
    header = [ln.text for ln in lines[:HEADER_LINES]]

    for text in header:
        label = re.match(r"\s*(?:full\s+)?name\s*[:\-]\s*(.+)", text, re.IGNORECASE)
        if label:
            found.update(label.group(1).split())
            break
        if _looks_like_name(text.split("|")[0].strip()):
            # Only the first name-like line: a later "Software Engineer" headline
            # must not be treated as a name.
            found.update(text.split("|")[0].split())
            break

    # spaCy is only a fallback for unusual headers (e.g. name and title on one
    # line), because it sometimes tags tools such as "Django" as a PERSON.
    if not found:
        doc = _nlp()("\n".join(header))
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                found.update(ent.text.split())

    # Drop single letters and initials ("A.") – too short to remove safely everywhere.
    tokens = {t.strip(".,") for t in found}
    return sorted(t for t in tokens if len(t) > 2 and t.lower() not in NOT_A_NAME)


def _redact_header_locations(lines: list[ResumeLine], counts: Counter) -> dict[int, str]:
    """City and state in the contact header are part of the address.

    Only the header is checked: a city in a job entry ("Infosys, Bengaluru")
    is weaker evidence of identity. A header segment between "|" separators
    that reads "City, State" (optionally with a PIN/ZIP) becomes [LOCATION].

    spaCy was tried first and rejected: en_core_web_sm tags "Chennai" as ORG,
    "Tamil Nadu" as PERSON and "Austin" as PERSON, so a pattern is more reliable.
    """
    out: dict[int, str] = {}
    for line in lines[:HEADER_LINES]:
        segments = line.text.split("|")
        for i, seg in enumerate(segments):
            if CITY_STATE.fullmatch(seg.strip()):
                segments[i] = seg.replace(seg.strip(), "[LOCATION]")
                counts["LOCATION"] += 1
        out[line.id] = "|".join(segments)
    return out


def _object_her_positions(text: str) -> set[int]:
    """Character offsets where "her" is an object pronoun rather than possessive."""
    if not re.search(r"\bher\b", text, re.IGNORECASE):
        return set()
    # Tag PRP is a personal pronoun ("them"), PRP$ a possessive one ("their").
    return {t.idx for t in _nlp()(text) if t.lower_ == "her" and t.tag_ == "PRP"}


def _replace_gendered(text: str, counts: Counter) -> str:
    object_her: set[int] = set()

    def repl(m: re.Match[str]) -> str:
        word = m.group(1)
        out = "them" if m.start() in object_her else GENDERED[word.lower()]
        counts["GENDERED"] += 1
        if out and word[0].isupper() and not out.startswith("["):
            out = out[0].upper() + out[1:]
        return out

    text, n = TITLE_RE.subn("", text)
    counts["GENDERED"] += n
    object_her = _object_her_positions(text)  # offsets must match the text being substituted
    text = GENDERED_RE.sub(repl, text)
    return re.sub(r"\s{2,}", " ", text).strip()


# --- Public API ---------------------------------------------------------------


def redact_lines(lines: list[ResumeLine]) -> RedactionResult:
    counts: Counter = Counter()
    name_tokens = find_name_tokens(lines)
    # Case-sensitive (as written, or ALL CAPS) so a name like "Will" does not
    # remove the common word "will" from the rest of the resume.
    variants = sorted({v for t in name_tokens for v in (t, t.upper())}, key=len, reverse=True)
    name_re = re.compile(r"\b(?:" + "|".join(map(re.escape, variants)) + r")\b") if variants else None

    header = _redact_header_locations(lines, counts)
    out: list[ResumeLine] = []
    for line in lines:
        t = header.get(line.id, line.text)
        # Order matters: emails and links first, so their parts are not seen as names or phones.
        t = _sub(EMAIL, "[EMAIL]", t, counts, "EMAIL")
        t = _sub(URL, "[LINK]", t, counts, "LINK")
        t = _sub(BARE_DOMAIN, "[LINK]", t, counts, "LINK")
        t = _redact_phones(t, counts)
        for key, pattern in LABELLED_FIELDS.items():
            t = _sub(pattern, f"[{key}]", t, counts, key)
        t = _sub(STREET, "[ADDRESS]", t, counts, "ADDRESS")
        t = _sub(PIN_OR_ZIP, "[ADDRESS]", t, counts, "ADDRESS")
        # Generic patterns first, so "SRM Institute of Science and Technology" is
        # removed whole before the list entry "SRM" can split it.
        for pattern in COLLEGE_PATTERNS:
            t = _sub(pattern, "[COLLEGE]", t, counts, "COLLEGE")
        t = _sub(_college_list_re(), "[COLLEGE]", t, counts, "COLLEGE")
        if name_re:
            t = _sub(name_re, "[NAME]", t, counts, "NAME")
        t = _replace_gendered(t, counts)
        out.append(ResumeLine(id=line.id, text=t or "[REDACTED]"))

    return RedactionResult(lines=out, counts=counts, name_tokens=name_tokens)
