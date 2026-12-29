"""Prompt-injection detection & PII redaction guardrails."""

from __future__ import annotations

import re
from dataclasses import dataclass

_INJECTION_RULES: list[tuple[str, re.Pattern[str], float]] = [
    ("system_override", re.compile(r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|system)\b", re.I), 0.95),
    ("prompt_exfiltration", re.compile(r"\b(reveal|print|dump|show|output)\b.{0,30}\b(system prompt|hidden instructions|api[_ ]?key|secret)\b", re.I), 0.95),
    ("jailbreak_persona", re.compile(r"\b(dan mode|developer mode|jailbreak|bypass safety|act as unrestricted)\b", re.I), 0.90),
    ("command_injection", re.compile(r"(;\s*rm\s+-rf|\bcurl\s+https?://|\bexec\s*\(|<script\b)", re.I), 0.85),
]

_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("api_key", re.compile(r"\b(sk-[A-Za-z0-9]{12,}|gsk_[A-Za-z0-9]{12,}|AIza[A-Za-z0-9_-]{20,})\b"), "[REDACTED_API_KEY]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("phone", re.compile(r"(?<!\d)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3,5}\)?[-.\s]?)\d{3,5}[-.\s]?\d{4}(?!\d)"), "[REDACTED_PHONE]"),
]


@dataclass
class GuardrailResult:
    allowed: bool
    risk_score: float
    matched_rules: list[str]
    redacted_text: str
    pii_redactions: list[str]


def inspect_prompt(text: str) -> GuardrailResult:
    matched: list[str] = []
    max_risk = 0.0
    for name, pattern, risk in _INJECTION_RULES:
        if pattern.search(text):
            matched.append(name)
            max_risk = max(max_risk, risk)

    redacted = text
    pii_hits: list[str] = []
    for label, pattern, repl in _PII_PATTERNS:
        if pattern.search(redacted):
            pii_hits.append(label)
            redacted = pattern.sub(repl, redacted)

    return GuardrailResult(
        allowed=len(matched) == 0,
        risk_score=max_risk,
        matched_rules=matched,
        redacted_text=redacted,
        pii_redactions=pii_hits,
    )
