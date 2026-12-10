"""Australian and Indian identifiers: check digits, plus rules that stop ordinary numbers being flagged.

Pure Python, so it is testable without Presidio; pii.py wraps find_ids() as a Presidio recognizer.
A number is flagged only in the shape the ID is issued in and only if its check digit passes.
Shapes shared with everyday data (bare digit runs, the 3-3-3 form used by both TFN and ACN,
lower-case PAN, UPI IDs) also need a naming word within CONTEXT_WINDOW characters.
Method, sources and measured false-positive rates: docs/personal-data-ids.md.
"""
import re
from typing import Iterable, Iterator, Optional

AU_ABN = "AU_ABN"
AU_ACN = "AU_ACN"
AU_TFN = "AU_TFN"
AU_MEDICARE = "AU_MEDICARE"
IN_AADHAAR = "IN_AADHAAR"
IN_PAN = "IN_PAN"
IN_UPI_ID = "IN_UPI_ID"

ID_ENTITIES = frozenset({AU_ABN, AU_ACN, AU_TFN, AU_MEDICARE, IN_AADHAAR, IN_PAN, IN_UPI_ID})

CONTEXT_WINDOW = 40

_CONTEXT_WORDS = {
    AU_ABN: ("abn", "business number"),
    AU_ACN: ("acn", "company number"),
    AU_TFN: ("tfn", "tax file"),
    AU_MEDICARE: ("medicare",),
    IN_AADHAAR: ("aadhaar", "aadhar", "uidai"),
    IN_PAN: ("pan", "permanent account"),
    IN_UPI_ID: ("upi", "vpa", "gpay", "google pay", "phonepe", "paytm", "bhim"),
}


def _context_regex(words: Iterable[str]) -> "re.Pattern":
    # Short acronyms must stand alone ("pan" not "pancake"); phrases may run on ("taxfilenumber").
    parts = []
    for w in words:
        body = w.replace(" ", r"[\s_-]*")
        parts.append(body + r"(?![a-z])" if len(w) <= 4 else body)
    return re.compile(r"(?<![a-z])(?:" + "|".join(parts) + ")")


_CONTEXT_RE = {e: _context_regex(ws) for e, ws in _CONTEXT_WORDS.items()}


def has_context(text: str, start: int, end: int, entity: str) -> bool:
    """True when a naming word for `entity` sits within CONTEXT_WINDOW characters of text[start:end]."""
    before = text[max(0, start - CONTEXT_WINDOW):start].lower()
    after = text[end:end + CONTEXT_WINDOW].lower()
    rx = _CONTEXT_RE[entity]
    return bool(rx.search(before) or rx.search(after))


# --- check digits -----------------------------------------------------------

def abn_valid(digits: str) -> bool:
    """ABR method: subtract 1 from the first digit, weight, sum, divisible by 89."""
    if len(digits) != 11 or not digits.isdigit() or digits[0] == "0":
        return False
    n = [int(c) for c in digits]
    n[0] -= 1
    weights = (10, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19)
    return sum(a * b for a, b in zip(n, weights)) % 89 == 0


def acn_valid(digits: str) -> bool:
    """Weights 8..1 on the first 8 digits; the 9th is the complement of the sum mod 10."""
    if len(digits) != 9 or not digits.isdigit():
        return False
    total = sum(int(c) * w for c, w in zip(digits[:8], range(8, 0, -1)))
    return (10 - total % 10) % 10 == int(digits[8])


def tfn_valid(digits: str) -> bool:
    """9-digit TFN: weighted sum divisible by 11. Older 8-digit TFNs are not detected."""
    if len(digits) != 9 or not digits.isdigit():
        return False
    weights = (1, 4, 3, 7, 5, 8, 6, 9, 10)
    return sum(int(c) * w for c, w in zip(digits, weights)) % 11 == 0


def medicare_valid(digits: str) -> bool:
    """10 digits (an 11th, the individual reference number, is ignored); first digit 2-6;
    the 9th digit is the weighted sum of the first 8 mod 10."""
    if len(digits) not in (10, 11) or not digits.isdigit() or digits[0] not in "23456":
        return False
    weights = (1, 3, 7, 9, 1, 3, 7, 9)
    return sum(int(c) * w for c, w in zip(digits[:8], weights)) % 10 == int(digits[8])


_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6), (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2), (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_valid(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def aadhaar_valid(digits: str) -> bool:
    """12 digits, never starting 0 or 1, Verhoeff check digit; palindromes rejected as python-stdnum does."""
    if len(digits) != 12 or not digits.isdigit() or digits[0] in "01" or digits == digits[::-1]:
        return False
    return verhoeff_valid(digits)


_PAN_SHAPE = re.compile(r"[A-Z]{3}[ABCFGHJKLPT][A-Z][0-9]{4}[A-Z]")


def pan_valid(text: str) -> bool:
    """Structure only: the PAN's last letter is a check character, but its method is not published.
    4th letter is the holder type; serial 0000 is never issued."""
    t = text.upper()
    return bool(_PAN_SHAPE.fullmatch(t)) and t[5:9] != "0000"


# --- finding them in text ---------------------------------------------------

# Digits must not touch other digits, letters, decimals, or a further digit group.
_L = r"(?<![\w.])(?<!\d[ -])"
_R = r"(?![\w])(?![ -]\d)(?!\.\d)"
_S = r"[ -]"


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


# (entity, pattern, validator, needs naming word)
_DIGIT_RULES = (
    (AU_ABN, re.compile(_L + r"\d{2}" + _S + r"\d{3}" + _S + r"\d{3}" + _S + r"\d{3}" + _R), abn_valid, False),
    (AU_MEDICARE, re.compile(_L + r"[2-6]\d{3}" + _S + r"\d{5}" + _S + r"\d(?:[ /-]\d)?" + _R), medicare_valid, False),
    (IN_AADHAAR, re.compile(_L + r"[2-9]\d{3}" + _S + r"\d{4}" + _S + r"\d{4}" + _R), aadhaar_valid, False),
    (AU_TFN, re.compile(_L + r"\d{3}" + _S + r"\d{3}" + _S + r"\d{3}" + _R), tfn_valid, True),
    (AU_ACN, re.compile(_L + r"\d{3}" + _S + r"\d{3}" + _S + r"\d{3}" + _R), acn_valid, True),
    (AU_ABN, re.compile(_L + r"\d{11}" + _R), abn_valid, True),
    (AU_MEDICARE, re.compile(_L + r"\d{10,11}" + _R), medicare_valid, True),
    (IN_AADHAAR, re.compile(_L + r"\d{12}" + _R), aadhaar_valid, True),
    (AU_TFN, re.compile(_L + r"\d{9}" + _R), tfn_valid, True),
    (AU_ACN, re.compile(_L + r"\d{9}" + _R), acn_valid, True),
)

_PAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}[0-9]{4}[A-Za-z](?![A-Za-z0-9])")

# A UPI ID is name@handle with no dot after the handle, which is what keeps e-mail addresses out.
_UPI_RE = re.compile(
    r"(?<![\w.@+-])([A-Za-z0-9][A-Za-z0-9._-]{1,255})@([A-Za-z][A-Za-z0-9]{1,63})(?![\w@-]|\.[A-Za-z0-9])"
)
_IN_MOBILE = re.compile(r"(?:91)?[6-9]\d{9}")


def find_ids(text: str, entities: Optional[Iterable[str]] = None) -> Iterator[tuple]:
    """Yield (entity, start, end) for each identifier found. One span is reported once."""
    wanted = ID_ENTITIES if entities is None else ID_ENTITIES & set(entities)
    if not text or not wanted:
        return
    taken = set()

    def emit(entity, start, end):
        if (start, end) in taken:
            return None
        taken.add((start, end))
        return (entity, start, end)

    for entity, rx, valid, needs_context in _DIGIT_RULES:
        if entity not in wanted:
            continue
        for m in rx.finditer(text):
            if not valid(_digits(m.group())):
                continue
            if needs_context and not has_context(text, m.start(), m.end(), entity):
                continue
            hit = emit(entity, m.start(), m.end())
            if hit:
                yield hit

    if IN_PAN in wanted:
        for m in _PAN_RE.finditer(text):
            s = m.group()
            if not pan_valid(s):
                continue
            if s != s.upper() and not has_context(text, m.start(), m.end(), IN_PAN):
                continue
            hit = emit(IN_PAN, m.start(), m.end())
            if hit:
                yield hit

    if IN_UPI_ID in wanted:
        for m in _UPI_RE.finditer(text):
            if not (_IN_MOBILE.fullmatch(m.group(1)) or has_context(text, m.start(), m.end(), IN_UPI_ID)):
                continue
            hit = emit(IN_UPI_ID, m.start(), m.end())
            if hit:
                yield hit
