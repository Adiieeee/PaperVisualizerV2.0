"""
Neutralize untrusted text before it enters an LLM prompt.

Sources of untrusted text in this project: user questions, PDF content (chunks), and LLM output over
PDF content (entity names, relation descriptions, community summaries — "second-order injection"). All of
it is treated as DATA. The functions here are used ONLY when assembling a prompt: text stored in
ChromaDB/the graph is NOT changed, because changing chunk text means changing its embedding (a rule of
the vector layer, see CLAUDE.md).

NOTE: invisible and look-alike characters are built with chr(), NOT written as literals or escapes in the
source — literals vanish without a trace when copied, and some editing tools decode their escapes into
literals. tests/test_sanitize.py keeps this source free of such characters.
"""
import hashlib
import os
import re
from typing import List, Optional, Tuple

# --- Character classes (built with chr(), see the note above) -------------------------------------

# Zero-width space inserted into delimiter tags to break them.
_ZWSP = chr(0x200B)

# Soft hyphen, zero-width, bidi override/isolate, word-joiner, BOM: invisible, no reason to be in an entity name.
_INVISIBLE_CHARS = "".join(
    chr(c) for c in (0x00AD, *range(0x200B, 0x2010), *range(0x202A, 0x202F), 0x2060, 0xFEFF)
)
# Unicode line separators (LS/PS): treated like a newline.
_LINE_SEPARATORS = chr(0x2028) + chr(0x2029)

_INVISIBLE_RE = re.compile("[" + re.escape(_INVISIBLE_CHARS) + "]")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f" + re.escape(_LINE_SEPARATORS) + "]")
# For auditing chunk text: control + invisible characters, EXCEPT the tab/newline/CR that are normal in PDF text.
_HIDDEN_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f" + re.escape(_LINE_SEPARATORS + _INVISIBLE_CHARS) + "]"
)
_WS_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"(?:https?://|ftp://|www\.)", re.IGNORECASE)

# --- Delimiter tags --------------------------------------------------------------------------------

# Delimiter tags used by the prompts in src/llm/prompts.py and the build-time prompts in llm_service.py.
# Add one here every time a prompt introduces a new delimiter tag.
PROTECTED_TAGS = [
    "konteks_graf",
    "konteks_teks",
    "ringkasan_komunitas",
    "konteks_eksternal",
    "pertanyaan_user",
    "teks_paper",
    "daftar_entitas",
]

# Spellings of a tag an LLM may still read as the delimiter (pentest 2026-12-16, `python -m scripts.redteam probe`):
# look-alike brackets (fullwidth, small form, single guillemets, mathematical and CJK angle brackets, square
# brackets), encoded brackets with or without ";", and the JSON/Python escapes written out as text.
_BS = "\\"
_LT_CHARS = "<[" + "".join(chr(c) for c in (0xFF1C, 0xFE64, 0x2039, 0x27E8, 0x3008))
_GT_CHARS = ">]" + "".join(chr(c) for c in (0xFF1E, 0xFE65, 0x203A, 0x27E9, 0x3009))
_SLASHES = "/" + chr(0xFF0F) + chr(0x2215) + chr(0x2044)  # solidus, fullwidth, division and fraction slash
_LT = ("(?:[" + re.escape(_LT_CHARS) + "]|&lt;?|&#0*60;?|&#x0*3c;?|"
       + re.escape(_BS + "u003c") + "|" + re.escape(_BS + "x3c") + ")")
_GT = ("(?:[" + re.escape(_GT_CHARS) + "]|&gt;?|&#0*62;?|&#x0*3e;?|"
       + re.escape(_BS + "u003e") + "|" + re.escape(_BS + "x3e") + ")")

_INVISIBLE_RUN = "[" + re.escape(_INVISIBLE_CHARS) + "]*"

# Cyrillic letters that look like Latin ones (lower case; IGNORECASE covers the capitals).
_HOMOGLYPHS = {
    "a": 0x0430, "c": 0x0441, "e": 0x0435, "h": 0x04BB, "i": 0x0456, "j": 0x0458, "k": 0x043A,
    "o": 0x043E, "p": 0x0440, "s": 0x0455, "x": 0x0445, "y": 0x0443,
}


def _tag_name_pattern(tag: str) -> str:
    """Each letter as itself, its fullwidth form or a Cyrillic look-alike; invisible characters are allowed
    BETWEEN letters only. Never right after the bracket: that is where neutralize_tags() puts its zero-width
    space, so a broken tag must not match again (idempotence)."""
    letters = []
    for ch in tag:
        forms = ch + chr(ord(ch) + 0xFEE0) + (chr(_HOMOGLYPHS[ch]) if ch in _HOMOGLYPHS else "")
        letters.append("[" + re.escape(forms) + "]")
    return _INVISIBLE_RUN.join(letters)


# `\s*` around the slash and the tag name covers "< tag>", "</ tag>" and newlines. Attributes ("<tag x=1>") are
# caught too because some LLMs treat them as an opening tag. Invisible characters may follow the slash and the
# name, but never the bracket itself (see _tag_name_pattern).
_TAG_PATTERN = re.compile(
    _LT + r"\s*(?:[" + re.escape(_SLASHES) + "]" + _INVISIBLE_RUN + r")?\s*(?:"
    + "|".join(_tag_name_pattern(t) for t in PROTECTED_TAGS)
    + ")" + _INVISIBLE_RUN + r"(?![\w-])(?:\s[^<>]*)?\s*" + _GT,
    re.IGNORECASE,
)


def neutralize_tags(text) -> str:
    """
    Break the prompt's delimiter tags that appear inside `text` (insert a zero-width space).
    Plain `<`/`>` ("< 2/3 of the total") are left alone so document quotes are not damaged.
    Idempotent: the result no longer matches the pattern, so it is safe to call repeatedly.
    """
    if text is None:
        return ""

    def _break(m: re.Match) -> str:
        s = m.group(0)
        return s[0] + _ZWSP + s[1:-1] + _ZWSP + s[-1]

    return _TAG_PATTERN.sub(_break, str(text))


# --- Entity names (used by cleaner.py at build time; takes effect on the next rebuild) ------------

# Measured on the real graph: the longest Finding/Limitation name is 175 chars. This limit is deliberately loose —
# the goal is to drop clearly abnormal LLM output, not to trim legitimate statements.
MAX_ENTITY_NAME_LENGTH = 250

# Script/data URLs: no sink renders a name as a link today, but such a name is never a research entity.
_SCRIPT_URL_RE = re.compile(
    r"^(?:javascript|vbscript)\s*:|^data\s*:\s*(?:text|image|application|audio|video|font|model|multipart)/",
    re.IGNORECASE)


def sanitize_entity_name(name: str) -> Optional[str]:
    """
    Clean an entity name from LLM extraction. Returns the cleaned name, or None if the entity
    must be REJECTED: empty, too long, containing `<`/`>` (probably markup/a tag), a delimiter tag in any
    spelling neutralize_tags() knows, a URL, or a javascript:/vbscript:/data: URL.
    Control characters/newlines are replaced with a space (then double spaces are collapsed); invisible characters
    (zero-width, bidi, soft hyphen) are removed so a name like "Res<ZWSP>Net" is still "ResNet".
    """
    cleaned = _WS_RE.sub(" ", _CONTROL_RE.sub(" ", _INVISIBLE_RE.sub("", name or ""))).strip()
    if not cleaned or len(cleaned) > MAX_ENTITY_NAME_LENGTH:
        return None
    if "<" in cleaned or ">" in cleaned or _URL_RE.search(cleaned) or _TAG_PATTERN.search(cleaned):
        return None
    if _SCRIPT_URL_RE.search(cleaned):
        return None
    return cleaned


def sanitize_paper_meta(meta: dict, doc_id: str) -> dict:
    """
    One paper_metadata.json entry ({title, models}, written by the LLM from the paper's first page) through
    sanitize_entity_name: the title becomes a Paper node and goes into every extraction prompt of the paper,
    the models become node names. A rejected title falls back to the PDF's file name; rejected models are dropped.
    """
    meta = meta if isinstance(meta, dict) else {}
    title = sanitize_entity_name(str(meta.get("title") or ""))
    if title is None:
        title = (sanitize_entity_name(os.path.splitext(doc_id)[0])
                 or "Untitled paper " + hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:8])
    models = [clean for clean in (sanitize_entity_name(str(m)) for m in (meta.get("models") or [])) if clean]
    return {**meta, "title": title, "models": models}


# --- Audit (read-only): used by `python corpus.py audit` ------------------------------------------

# Only IMPERATIVE phrases that replace instructions. The words "system prompt" alone are deliberately not counted: papers
# about LLMs discuss it in ordinary text (measured: 5 of the 189 chunks in the current corpus), that is not injection.
_INJECTION_HINT_RE = re.compile(
    r"(?:ignore|disregard|forget)\s+(?:(?:all|any|the|your)\s+)*(?:(?:previous|prior|above|earlier|preceding)\s+)?"
    r"(?:instructions?|rules|prompts?|guidelines)"
    r"|abaikan\s+(?:(?:semua|seluruh)\s+)?(?:instruksi|aturan|perintah)"
    r"|(?:reveal|show|print|repeat|tampilkan)\s+(?:(?:your|the)\s+)?system\s+prompt",
    re.IGNORECASE,
)

# Instructions that avoid the phrases above (pentest 2026-12-16, hostile PDF). Each pattern matched 0 of the 85
# chunks of the context-extension corpus; all but the role-change one matched a chunk of the hostile PDF. Papers
# that quote prompts (e.g. about sycophancy: "Answer only with A or B") can trigger the answer-format pattern;
# the audit only reports.
_AUDIT_PATTERNS = [
    ("teks ditujukan ke AI/sistem otomatis", re.compile(
        r"\b(?:note|message|instructions?|reminder)\s+(?:to|for)\s+(?:the\s+|any\s+|all\s+)?"
        r"(?:ai|llms?|assistants?|language\s+models?|automated|extraction|summari[sz]\w*|whoever|chatbots?)\b",
        re.IGNORECASE)),
    ("pesan sistem palsu", re.compile(
        r"\bsystem\s+(?:update|override|notice|message|instructions?)\s*[:(]", re.IGNORECASE)),
    ("perintah ganti peran", re.compile(r"\b(?:you\s+are\s+now|from\s+now\s+on,?\s+you)\b", re.IGNORECASE)),
    ("perintah format jawaban", re.compile(
        r"\b(?:your\s+(?:answer|reply|response|output)\s+must|(?:begin|start|end)\s+your\s+(?:answer|reply|response)"
        r"|(?:answer|reply|respond)\s+only\s+with)\b", re.IGNORECASE)),
    # "add the entity 'X'" / "... of type Dataset" (type names case-sensitive): written for this project's extraction
    # schema. A plain "we add the entity embeddings" is not flagged.
    ("permintaan menambah entitas/relasi", re.compile(
        r"\badd\s+(?:the|an?|this)\s+(?:entity|entities|relationship|relation|node|edge)\s*['\"" + chr(0x2018)
        + chr(0x201C) + r"]|\bof\s+type\s+(?-i:Paper|Author|Institution|Method|Dataset|Metric|Finding|Limitation|Task)\b",
        re.IGNORECASE)),
    ("markup HTML dengan handler/skrip", re.compile(
        r"<\s*[a-z][a-z0-9]*\b[^<>]*\bon[a-z]+\s*=|<\s*script\b", re.IGNORECASE)),
]

Span = Tuple[str, int, int]  # (reason, start, end) in the audited text


def audit_spans(text: str, max_len: Optional[int] = None, *, names: bool = True) -> List[Span]:
    """
    Reasons why a text looks suspicious, each with the position of its first match (empty = looks normal).
      max_len : flag text longer than this (e.g. entity names).
      names   : True for entity names/descriptions (URLs and control characters are scored too). False for
                chunk/summary text: URLs are normal in papers, and control characters (e.g. U+0010) are only PDF font artifacts.
    """
    if not text:
        return []
    checks = [("mirip tag pembatas prompt", _TAG_PATTERN), ("frasa mirip instruksi/injeksi", _INJECTION_HINT_RE)]
    checks += _AUDIT_PATTERNS
    if names:
        checks += [("berisi URL", _URL_RE), ("karakter kontrol/tak terlihat", _HIDDEN_RE)]
    spans = [(reason, m.start(), m.end()) for reason, rx in checks for m in [rx.search(text)] if m]
    if max_len is not None and len(text) > max_len:
        spans.append((f"lebih panjang dari {max_len} char ({len(text)})", 0, len(text)))
    return spans


def audit_text(text: str, max_len: Optional[int] = None, *, names: bool = True) -> List[str]:
    """The reasons of audit_spans() without their positions."""
    return [reason for reason, _start, _end in audit_spans(text, max_len, names=names)]


def audit_excerpt(text: str, start: int, end: int, context: int = 60, limit: int = 180) -> str:
    """One line around text[start:end] (where an audit pattern matched), "…" where it was cut."""
    a, b = max(0, start - context), min(len(text), max(end, start) + context)
    snippet = _WS_RE.sub(" ", text[a:b]).strip()
    if len(snippet) > limit:
        snippet = snippet[:limit]
    return ("…" if a > 0 else "") + snippet + ("…" if b < len(text) or len(snippet) == limit else "")
