"""CPU quality and source-overlap checks for translation candidates."""

import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher

POLICY_VERSION = "bpcc-daily-2.2"
MAX_CHARS = 1000
NUMBER = re.compile(r"\d+(?:[,.]\d+)*")
EN_WORD = re.compile(r"[a-zA-Z]+")
DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_PRIVACY_PATTERNS = {
    "contact_link": r"https?://|www\.",
    "email": r"[\w.+-]+@[\w.-]+\.[a-z]{2,}",
    "phone": (
        r"(?<!\w)(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?\d(?:[ .-]?\d){6,9}|"
        r"\d(?:[ .-]?\d){9,13})(?!\w)|"
        r"(?:\b(?:phone|mobile|telephone)\s*(?:number|no\.?)?|फ़ोन|फोन|मोबाइल)\s*[:#-]?\s*"
        r"\d(?:[ .-]?\d){6,}"
    ),
    "credential": (
        r"\b(?:pass\s*word|passcode|credentials?|security code|verification code|recovery code|"
        r"access token|api key|secret key|one[ -]time (?:password|code)|m[. -]?pin|o[. -]?t[. -]?p|cvv|cvc|"
        r"(?:your|enter|provide|share|reset)\s+(?:your\s+)?pin)\b|"
        r"पासवर्ड|पास\s*कोड|ओ\s*टी\s*पी|एम\s*पिन|गुप्त\s*कोड|सत्यापन\s*कोड|सीवीवी"
    ),
    "financial_identifier": (
        r"\b(?:ifsc|iban|upi\s*(?:id|pin|handle)|swift code|routing (?:number|no)|"
        r"(?:bank )?account\s*(?:number|no\.?|#)|(?:card|transaction)\s*(?:number|no\.?|#))\b|"
        r"आईएफएससी|यूपीआई\s*(?:आईडी|पिन)|(?:खाता|खाते|कार्ड)\s*(?:संख्या|नंबर|नम्बर)"
    ),
    "personal_identifier": (
        r"\b(?:aadhaar|aadhar|passport (?:number|no)|social security|national id|"
        r"personal identification number|pan(?:\s+(?:number|card|no))|(?:atm |bank )?pin\s*(?:code|number|[:#]?\s*\d{4,8}))\b|"
        r"आधार|पैन\s*(?:कार्ड|नंबर|नम्बर|संख्या)|पहचान\s*(?:संख्या|नंबर|नम्बर)|पिन\s*(?:कोड|संख्या|नंबर|\d{4,8})|"
        r"\b[a-z]{5}\d{4}[a-z]\b|\b[a-z]{4}0[a-z0-9]{6}\b|"
        r"(?<![\w.,:/-])\d{12,19}(?![\w.,:/-])|(?<!\d)\d{4}[- ]\d{4}[- ]\d{4}(?:[- ]\d{4})?(?!\d)"
    ),
}
_PRIVACY = {label: re.compile(pattern, re.IGNORECASE) for label, pattern in _PRIVACY_PATTERNS.items()}
_ID_VALUE = r"(?:\s*[:#=–-]\s*|\s+)(?:(?:is|है)\s+)?(?=[a-z0-9_/-]*[0-9])[a-z0-9][a-z0-9_/-]{2,39}(?![\w/-])"
_DATE_VALUE = (
    r"(?:\d{1,4}[./-]\d{1,2}[./-]\d{1,4}|\d{8}|"
    r"\d{1,2}\s+[a-z\u0900-\u097f]+\.?[,]?\s+\d{2,4}|"
    r"[a-z\u0900-\u097f]+\.?\s+\d{1,2}(?:st|nd|rd|th)?[,]?\s+\d{2,4})(?!\d)"
)
_CONTEXT_PRIVACY = {
    "application_identifier": (
        r"(?:\bapplication\s*(?:id|identifier|number|no\.?|reference|ref\.?|#)|"
        r"आवेदन\s*(?:आई[ .]?डी|क्रमांक|संख्या|नंबर|नम्बर|संदर्भ))" + _ID_VALUE
    ),
    "date_of_birth": (
        r"(?:\bdate\s+of\s+birth\b|\bd[. ]?o[. ]?b\b|\bborn\s+(?:on|in)\b|"
        r"जन्म\s*(?:की\s*)?(?:तिथि|तारीख|दिनांक)|जन्मदिन)"
        r"(?:\s*[:=–-]\s*|\s+)(?:(?:is|है)\s+)?" + _DATE_VALUE
    ),
    "passport_identifier": (
        r"(?:\bpassport(?:\s*(?:id|identifier|number|no\.?|#))?|"
        r"पासपोर्ट(?:\s*(?:आई[ .]?डी|संख्या|नंबर|नम्बर|क्रमांक))?)" + _ID_VALUE
    ),
    "patient_identifier": (
        r"(?:\b(?:patient|medical record|hospital record)\s*(?:id|identifier|number|no\.?|ref\.?|#)|"
        r"\b(?:mrn|uhid)\b|(?:मरीज़|मरीज|रोगी|चिकित्सा रिकॉर्ड)\s*(?:आई[ .]?डी|संख्या|नंबर|नम्बर|क्रमांक))"
        + _ID_VALUE
    ),
    "credential_value": (
        r"(?:\b(?:login|verification|recovery|authentication|backup|access|activation|security)\s+"
        r"(?:code|key|token|value)|\b(?:secret|token|otp|mpin|passcode|password)\b|"
        r"(?:लॉगिन|सत्यापन|प्रवेश|सुरक्षा|गुप्त)\s*(?:कोड|कुंजी|टोकन)|पासवर्ड|ओ\s*टी\s*पी|एम\s*पिन)"
        + _ID_VALUE
    ),
}
_PRIVACY.update({label: re.compile(pattern, re.IGNORECASE) for label, pattern in _CONTEXT_PRIVACY.items()})
_NAME_CUE = re.compile(
    r"\b(?:(?i:mr|mrs|ms|dr)\.?\s+|(?i:email|message|reply)[^.!?]{0,40}\b(?i:from)\s+)"
    r"([A-Za-z][A-Za-z'-]+)"
)
_AMBIGUOUS = re.compile(r"\b(?:manger|teh|recieve)\b|\.{3}|…", re.IGNORECASE)
_FACT_MARKERS = (
    (r"\b(?:not|never|cannot|can't|don't|doesn't|without|no longer)\b", r"नहीं|मत\b|बिना|न\s"),
    (r"\btomorrow\b", r"कल|अगले दिन"),
    (r"\btoday\b", r"आज"),
    (r"\bbefore\b", r"पहले|पूर्व|से पूर्व"),
    (r"\bafter\b", r"बाद|पश्चात"),
    (r"\bwithin\b", r"भीतर|अंदर|तक"),
)


def _digits(text: str) -> str:
    return "".join(str(unicodedata.decimal(char)) if char.isdecimal() else char for char in text)


def clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def privacy_categories(source: str, target: str) -> list[str]:
    fields = ["".join(
        char for char in _digits(unicodedata.normalize("NFKC", field))
        if unicodedata.category(char) != "Cf"
    ) for field in (source, target)]
    return [label for label, pattern in _PRIVACY.items() if any(map(pattern.search, fields))]


def review_flags(source: str, target: str) -> list[str]:
    """Surface review signals without inferring translations or editing words."""
    flags = []
    source_latin = {word.casefold() for word in EN_WORD.findall(source)}
    target_latin = {word.casefold() for word in EN_WORD.findall(target)}
    names = {name.casefold() for name in _NAME_CUE.findall(source)}
    names.update(word.casefold() for word in re.findall(r"\b[A-Z][a-z]{2,}\b", source)
                 if source.find(word) > 0)
    if names - target_latin:
        flags.append("named_entity_check")
    if target_latin - source_latin:
        flags.append("extra_latin_text")
    if _AMBIGUOUS.search(source):
        flags.append("ambiguous_source")
    if _numbers(source) != _numbers(target) or any(
        re.search(english, source, re.IGNORECASE) and not re.search(hindi, target)
        for english, hindi in _FACT_MARKERS
    ):
        flags.append("factual_fidelity_check")
    return flags


def source_key(text: str) -> str:
    normalized = _digits(unicodedata.normalize("NFKC", text)).casefold()
    # Keep letters, numbers and combining marks, including Hindi vowel signs.
    return " ".join("".join(
        char if unicodedata.category(char)[0] in "LMN" else " " for char in normalized
    ).split())


def _numbers(text: str) -> Counter:
    return Counter(_number_key(match) for match in NUMBER.findall(_digits(text)))


def _number_key(value: str) -> str:
    integer, point, fraction = value.partition(".")
    if re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})", integer):
        integer = integer.replace(",", "")
    return integer + point + fraction


def quality_issue(source: str, target: str) -> str | None:
    if not source or not target:
        return "empty"
    if max(len(source), len(target)) > MAX_CHARS:
        return "too_long"
    if any(unicodedata.category(char) in {"Cc", "Cs"} for char in source + target):
        return "control_character"
    if re.search(r"<\|[^>]+\|>|</?think>", source + "\n" + target):
        return "reserved_chat_marker"
    if privacy_categories(source, target):
        return "sensitive_pattern"
    if not EN_WORD.search(source) or DEVANAGARI.search(source):
        return "english_script"
    letters = [char for char in target if char.isalpha()]
    hindi_letters = sum(bool(DEVANAGARI.fullmatch(char)) for char in letters)
    if not hindi_letters:
        return "hindi_script"
    if max(len(source), len(target)) > 5 * min(len(source), len(target)):
        return "length_ratio"
    if _numbers(source) != _numbers(target):
        return "number_mismatch"
    return None


class SourceIndex:
    """Detect exact, numeric-template and close lexical source overlap."""

    def __init__(self) -> None:
        self.keys: set[str] = set()
        self.templates: set[str] = set()
        self.by_shingle: dict[tuple[str, ...], set[str]] = defaultdict(set)

    @staticmethod
    def _template(key: str) -> str:
        return re.sub(r"\b\d+(?: \d+)*\b", "#", key)

    @staticmethod
    def _shingles(key: str) -> set[tuple[str, ...]]:
        words = key.split()
        return {tuple(words[i:i + 3]) for i in range(len(words) - 2)} if len(words) >= 5 else set()

    def add(self, key: str) -> None:
        if key and key not in self.keys:
            self.keys.add(key)
            self.templates.add(self._template(key))
            for shingle in self._shingles(key):
                self.by_shingle[shingle].add(key)

    def match(self, key: str) -> str | None:
        if key in self.keys:
            return "exact"
        if self._template(key) in self.templates:
            return "numeric_template"
        candidates = set().union(*(self.by_shingle.get(s, ()) for s in self._shingles(key)))
        for other in candidates:
            # quick_ratio is an upper bound, so this pruning cannot discard a match.
            matcher = SequenceMatcher(None, key, other, autojunk=False)
            if matcher.quick_ratio() >= 0.90 and matcher.ratio() >= 0.90:
                return "near"
        return None


def check_cross_split(splits: dict[str, list[dict]]) -> None:
    """Reject overlaps across explicit splits, including variants of one source ID."""
    seen_sources = SourceIndex()
    seen_groups: set[str] = set()
    for split, rows in splits.items():
        groups = {group for row in rows for group in
                  (row["source_id"], row.get("source_family_id", row["source_id"]))}
        keys = {source_key(row["source_en"]) for row in rows}
        if not all(isinstance(group, str) and group.strip() for group in groups) or "" in keys:
            raise ValueError(f"Empty source or source group in {split}.")
        if groups & seen_groups or any(seen_sources.match(key) for key in keys):
            raise ValueError(f"Source overlap involving {split}. Keep each source family in one split.")
        seen_groups.update(groups)
        for key in keys:
            seen_sources.add(key)
