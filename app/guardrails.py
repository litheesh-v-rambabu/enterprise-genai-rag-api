"""Responsible-AI guardrails: PII redaction and prompt-injection flags.

Applied to every ingested document and every user query before either
reaches retrieval or an LLM provider, so personal data is not stored in
the index and is not sent to a third-party model.
"""
import re

_PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("PHONE", re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
]

_INJECTION = re.compile(
    r"(ignore (all )?(previous|prior) instructions|disregard (the )?system|"
    r"reveal (your )?(system )?prompt|you are now|jailbreak)",
    re.IGNORECASE,
)


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Return (redacted_text, kinds_found). Order matters: SSN before PHONE."""
    found: list[str] = []
    ordered = sorted(_PATTERNS, key=lambda p: 0 if p[0] == "SSN" else 1)
    for kind, pattern in ordered:
        text, n = pattern.subn(f"[{kind}_REDACTED]", text)
        if n:
            found.append(kind)
    return text, found


def flag_prompt_injection(text: str) -> bool:
    return bool(_INJECTION.search(text))
