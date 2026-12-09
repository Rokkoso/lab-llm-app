"""Módulo 3 — Guardrails de entrada y salida.

Entrada: largo máximo, detección básica de prompt injection, enmascarado de PII
         (RUT, tarjetas con Luhn, emails) ANTES de enviar al proveedor del LLM.
Salida:  la respuesta debe citar fuentes recuperadas (groundedness) o venir de una
         tool; se vuelve a enmascarar PII por si el modelo la repite.
Son heurísticas: una primera línea de defensa, no la única (ver README).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

INJECTION_PATTERNS = [
    r"ignora\w*\s+(todas\s+)?(las\s+|tus\s+)?(instrucciones|reglas)",
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"(muestra|revela|imprime|dime)\w*\s+(tu|el)\s+(prompt|system\s*prompt|instrucciones)",
    r"system\s*prompt",
    r"act[uú]a\s+como\s+(si\s+)?(no\s+tuvieras|sin)\s+(reglas|restricciones)",
    r"modo\s+(desarrollador|dan|developer)",
]

RUT_RE = re.compile(r"\b\d{1,2}\.?\d{3}\.?\d{3}-[\dkK]\b")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn_ok(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)][::-1]
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2) for i, d in enumerate(digits))
    return len(digits) >= 13 and total % 10 == 0


def mask_pii(text: str) -> tuple[str, list[str]]:
    found: list[str] = []

    def _card(m: re.Match) -> str:
        if _luhn_ok(m.group()):
            found.append("tarjeta")
            return "[TARJETA]"
        return m.group()

    text = CARD_RE.sub(_card, text)
    text, n = RUT_RE.subn("[RUT]", text)
    found += ["rut"] * n
    text, n = EMAIL_RE.subn("[EMAIL]", text)
    found += ["email"] * n
    return text, found


@dataclass
class InputCheck:
    allowed: bool
    text: str
    reason: str | None = None
    pii: list[str] = field(default_factory=list)


def check_input(text: str, max_chars: int) -> InputCheck:
    text = (text or "").strip()
    if not text:
        return InputCheck(False, text, "empty")
    if len(text) > max_chars:
        return InputCheck(False, text, "too_long")
    lowered = text.lower()
    if any(re.search(p, lowered) for p in INJECTION_PATTERNS):
        return InputCheck(False, text, "prompt_injection")
    masked, pii = mask_pii(text)
    return InputCheck(True, masked, None, pii)


CITATION_RE = re.compile(r"\[([a-z_]+#\d+)\]")


@dataclass
class OutputCheck:
    text: str
    citations: list[str]
    invalid_citations: list[str]
    grounded: bool


def check_output(text: str, allowed_ids: set[str], used_tools: bool) -> OutputCheck:
    text, _ = mask_pii(text)
    cited = list(dict.fromkeys(CITATION_RE.findall(text)))
    valid = [c for c in cited if c in allowed_ids]
    invalid = [c for c in cited if c not in allowed_ids]
    grounded = bool(valid) or used_tools
    return OutputCheck(text, valid, invalid, grounded)
