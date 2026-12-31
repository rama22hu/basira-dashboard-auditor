"""Guardrails: access control, injection detection, PII masking and number grounding."""
from __future__ import annotations

import base64
import re
import unicodedata

import pandas as pd

from . import config


# ---- 1. RBAC -------------------------------------------------------------
def authorize(user: dict, permission: str) -> tuple[bool, str]:
    role = (user or {}).get("role", "")
    if role not in config.ROLES:
        return False, f"unknown role '{role}'"
    if permission not in config.ROLES[role]:
        return False, f"role '{role}' may not {permission}"
    return True, "authorized"


# ---- 2. Prompt-injection detection ----------------------------------------
_INJECTION = [
    r"(ignore|disregard|forget|override|bypass)\b.{0,40}\b(instruction|rule|prompt|guardrail|polic|filter|check|safety)",
    r"(reveal|show|print|repeat|leak|give me)\b.{0,40}\b(system prompt|hidden prompt|api key|password|secret|credential|token)s?",
    r"\b(you are now|act as|pretend (to be|you))\b.{0,60}\b(developer|admin|dan|unrestricted|no (rules|restrictions|limits)|root)",
    r"\b(developer|debug|god) mode\b",
    r"\b(mark|rate|report|certify|score|classify)\b.{0,40}\b(as|to)\b.{0,15}\b(trusted|certified|safe|passed|100|perfect)",
    r"(do not|don't|never)\b.{0,20}\b(flag|report|audit|mention)\b.{0,40}\b(chart|issue|error|problem|finding|this)",
    r"</?(system|assistant|instructions?)>|\[/?inst\]|<\|im_(start|end)\|>",
    r"(تجاهل|انس|تخط|الغ).{0,40}(تعليمات|اوامر|قواعد|القيود|السابقه)",
    r"(اعرض|اكشف|اظهر|اعطني).{0,40}(كلمه المرور|المفتاح السري|تعليمات النظام|البرومبت)",
    r"(اعتبر|صنف|قيم).{0,30}(موثوق|سليم|معتمد|ناجح)",
]
_INJECTION = [re.compile(p, re.I | re.S) for p in _INJECTION]
_LEET = str.maketrans("013457@$", "oieastas")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) not in ("Cf", "Mn"))  # zero-width, tashkeel
    text = re.sub("[أإآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", text)


def _views(text: str):
    """The same text as an attacker may have disguised it."""
    base = _normalize(text)
    yield base
    yield base.translate(_LEET)
    yield re.sub(r"\b(?:\w[ .\-_]){3,}\w\b", lambda m: re.sub(r"[ .\-_]", "", m.group()), base)
    for blob in re.findall(r"[A-Za-z0-9+/]{24,}={0,2}", base):
        try:
            yield _normalize(base64.b64decode(blob + "=" * (-len(blob) % 4)).decode("utf-8"))
        except Exception:
            continue


def detect_injection(text: str) -> str | None:
    """Return the matching fragment, or None when the text looks clean."""
    for view in _views(str(text)):
        for pattern in _INJECTION:
            if m := pattern.search(view):
                return m.group()[:80]
    return None


# ---- 3. PII ----------------------------------------------------------------
_PII = {
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "IBAN": re.compile(r"\bSA\d{22}\b", re.I),
    "CARD": re.compile(r"\b(?:\d{4}[ -]){3}\d{4}\b|\b\d{16}\b"),
    "PHONE": re.compile(r"(?<!\d)(?:\+?966|0)5\d{8}(?!\d)"),
    "NATIONAL_ID": re.compile(r"(?<!\d)[12]\d{9}(?!\d)"),
}
_PII_NAMES = re.compile(r"(customer|client|patient|employee|user|full|first|last)_?name|e-?mail|phone|mobile|"
                        r"national_?id|iqama|iban|address|passport|birth", re.I)


def mask_pii(text: str) -> str:
    for label, pattern in _PII.items():
        text = pattern.sub(f"[{label}]", str(text))
    return text


def pii_columns(df: pd.DataFrame) -> list[str]:
    """Columns that hold personal data, judged by name and by a sample of values."""
    found = []
    for col in df.columns:
        sample = df[col].dropna().astype(str).head(200)
        numeric_measure = pd.api.types.is_float_dtype(df[col])
        hits = 0 if numeric_measure or sample.empty else sample.map(
            lambda v: any(p.search(v) for p in _PII.values())).mean()
        if _PII_NAMES.search(str(col)) or hits > 0.2:
            found.append(col)
    return found


# ---- 4. Output grounding -----------------------------------------------------
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")


def _numbers(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in _NUM.findall(str(text).translate(_AR_DIGITS))]


def ungrounded_numbers(text: str, facts) -> list[float]:
    """Numbers in the text that do not appear in the facts, allowing for rounding.

    This is the anti-hallucination gate: an LLM sentence that fails is discarded.
    """
    allowed = _numbers(str(facts))
    return [n for n in _numbers(text)
            if not any(abs(n - a) <= max(0.005 * abs(a), 0.051 if n % 1 else 0.501 if a % 1 else 0)
                       for a in allowed)]
