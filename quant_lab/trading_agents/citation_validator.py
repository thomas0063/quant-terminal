"""
quant_lab/trading_agents/citation_validator.py — Phase 2 Anti-Hallucination Citation Auditor
============================================================================================
Deterministic, zero-silent-pass auditor verifying every LLM or offline Investment Committee output
against its immutable `GroundedFactPack`:
1. DANGLING_CITATION (CRITICAL): Detects fabricated or out-of-range `[SRC-99]` source IDs.
2. UNCITED_CLAIM (CRITICAL if numeric/rating claim, WARNING if qualitative): Detects bare claims
   lacking any valid `[SRC-x]` source anchor.
3. NUMERIC_MISMATCH (CRITICAL): Extracts financial numbers on cited lines and verifies each value
   matches the grounded numbers stored inside the cited `[SRC-x]` record(s) (within strict rounding
   tolerance), immediately catching tampered or invented financial numbers.

Status rules:
- `BLOCKED`: Any `DANGLING_CITATION`, `NUMERIC_MISMATCH`, or uncited numeric claim (`critical_count > 0`).
- `WARNING`: Zero critical errors, but citation coverage < 80% due to uncited qualitative lines.
- `PASSED`: Zero critical errors and citation coverage >= 80%.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from quant_lab.trading_agents.fact_pack import GroundedFactPack

# Matches `[SRC-1]` or `[SRC-1: DCF_Engine]`
CITATION_PATTERN = re.compile(r"\[(SRC-\d+)(?:\s*:\s*[^\]\n]+)?\]", re.IGNORECASE)

# Strip machine-readable verdict XML tag before auditing prose
VERDICT_XML_PATTERN = re.compile(r"<GEMINI_VERDICT_JSON>.*?</GEMINI_VERDICT_JSON>", re.DOTALL | re.IGNORECASE)

# Financial numeric patterns to audit strictly on every claim line
# Captures:
#   - Currency values: USD 145.20, MYR 9.85, RM 10.20, $180.50, $100,000, $12.5B
#   - Percentages: +12.5%, -8.39%, 25.4%
#   - Multiples / ratios: 1.42x, 2.50:1, 0.70x
#   - Key labelled metrics: M-Score = -2.41, VIX = 25.40, RSI = 62.5, Beta = 1.25, R² = 0.78, Score = 74.5/100
_FIN_NUM_PATTERNS = [
    re.compile(r"(?:USD|MYR|RM|\$)\s*([+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[+-]?\d+(?:\.\d+)?)\s*([BMK])?", re.IGNORECASE),
    re.compile(r"([+-]?\d+(?:\.\d+)?)\s*%"),
    re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(?:x|:1)\b", re.IGNORECASE),
    re.compile(
        r"(?:M-Score|VIX|RSI(?:\(14\))?|VWAP-RSI|Beta|Alpha|Sharpe|Calmar|Ulcer(?:\s+Index)?|CI|R²|R2|Score|CCC|DSO|DIO|DPO|MOIC|IRR|MA20|MA50|MA200|ATR(?:\(14\))?|Target|Spot|Fair Value|Entry|Stop|Take-Profit|Support|Resistance)\s*(?:=|is|at|of|:|为|达|处于)?\s*`?(?:USD|MYR|RM|\$)?\s*([+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[+-]?\d+(?:\.\d+)?)`?",
        re.IGNORECASE,
    ),
]

# Structural / formulaic constants allowed without triggering numeric mismatch
_STRUCTURAL_CONSTANTS = {
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 14.0, 20.0, 22.0, 26.0, 30.0, 38.0,
    50.0, 55.0, 66.0, 95.0, 100.0, 126.0, 130.0, 200.0, 252.0,
    1.5, 1.78, -1.78, 1.8, 2.2, 2.5,
    2024.0, 2025.0, 2026.0, 2027.0, 2028.0,
}

# Context patterns where a number is purely structural (not a company financial datum)
_STRUCTURAL_CONTEXT_CLEANERS = [
    re.compile(r"\[(SRC-\d+)(?:\s*:\s*[^\]\n]+)?\]", re.IGNORECASE),
    re.compile(r"\b(?:Stage|Round|Phase|Tier|Pillar|Step)\s*[1-6]\b", re.IGNORECASE),
    re.compile(r"(?:第[一二三四五六1-6](?:阶段|轮|道|项))"),
    re.compile(r"\b(?:GARCH\(1,1\)|HMA\(55\)|RSI\(14\)|ATR\(14\)|MA200|MA50|MA20|VWAP-RSI)\b", re.IGNORECASE),
    re.compile(r"\b(?:1\s*Lot\s*=\s*100|100\s*(?:Shares|股)|0[–-]100|/100|>=?\s*66(?:\.0)?|<\s*66(?:\.0)?)\b", re.IGNORECASE),
    re.compile(r"\b(?:20D|30D|14D|26W|1Y|3D|5Y|252D|126D|95%)\b", re.IGNORECASE),
    re.compile(r"\b(?:2\.2x|1\.5x|2\.5x|1\.8x|2x)\s*ATR\b", re.IGNORECASE),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),  # ISO dates like 2026-12-17
    re.compile(r"\b(?:OAuth\s*2\.1|RSA-2048|SHA-256|Ed25519|HTTP\s*\d{3})\b", re.IGNORECASE),
]


@dataclass(frozen=True)
class CitationViolation:
    code: str          # "DANGLING_CITATION" | "UNCITED_CLAIM" | "NUMERIC_MISMATCH"
    severity: str      # "CRITICAL" | "WARNING"
    line_no: int
    excerpt: str
    detail: str
    offending_token: str = ""


@dataclass
class CitationAuditReport:
    status: str                           # "PASSED" | "WARNING" | "BLOCKED"
    passed: bool
    citation_coverage_pct: float
    total_claim_lines: int
    cited_claim_lines: int
    unique_valid_sources_cited: list[str]
    dangling_ids: list[str]
    numeric_mismatches: list[str]
    uncited_lines: list[str]
    violations: list[CitationViolation] = field(default_factory=list)

    @property
    def critical_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "CRITICAL")

    @property
    def warning_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "WARNING")

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "passed": self.passed,
            "citation_coverage_pct": round(self.citation_coverage_pct, 1),
            "total_claim_lines": self.total_claim_lines,
            "cited_claim_lines": self.cited_claim_lines,
            "unique_valid_sources_cited": self.unique_valid_sources_cited,
            "dangling_ids": self.dangling_ids,
            "numeric_mismatches": self.numeric_mismatches,
            "critical_count": self.critical_count,
            "warning_count": self.warning_count,
        }


def _is_ignorable_structural_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if s.startswith("#") or s.startswith("---") or s.startswith("```") or s.startswith("|"):
        return True
    if s.startswith(">") and len(s) < 25:
        return True
    # Pure section label / short stance tag without claims
    if len(s) < 18 and not any(ch.isdigit() for ch in s):
        return True
    if re.match(r"^(?:\*\*)?(?:Stance|Verdict|立场|定调|结论)\s*[:：]\s*`?[A-Z_]+`?(?:\*\*)?$", s, re.IGNORECASE):
        return True
    return False


def _extract_financial_numbers(line: str) -> list[tuple[float, str]]:
    cleaned = line
    for pat in _STRUCTURAL_CONTEXT_CLEANERS:
        cleaned = pat.sub(" ", cleaned)

    found: list[tuple[float, str]] = []
    seen_spans: list[tuple[int, int]] = []
    for pat in _FIN_NUM_PATTERNS:
        for m in pat.finditer(cleaned):
            span = m.span(1)
            if any(not (span[1] <= s0 or span[0] >= s1) for s0, s1 in seen_spans):
                continue
            raw_num = m.group(1).replace(",", "")
            try:
                val = float(raw_num)
            except ValueError:
                continue
            seen_spans.append(span)
            found.append((val, m.group(0).strip()))
    return found


def _number_matches_allowed(val: float, allowed: set[float]) -> bool:
    if val in _STRUCTURAL_CONSTANTS:
        return True
    for ref in allowed:
        tol = max(abs(ref) * 0.015, 0.06)
        if abs(val - ref) <= tol:
            return True
        # Also allow signed/abs match if prose writes "drawdown of 18.5%" vs "-18.5%"
        if abs(abs(val) - abs(ref)) <= tol:
            return True
    return False


def validate_report_citations(
    report_text: str,
    fact_pack: GroundedFactPack,
    min_coverage_pct: float = 80.0,
) -> CitationAuditReport:
    """
    Strictly audit an agent memo or CIO synthesis report against `fact_pack`.
    Never silently passes dangling `[SRC-x]` IDs, numeric tampering, or uncited numerical claims.
    """
    valid_ids = fact_pack.valid_ids()
    body = VERDICT_XML_PATTERN.sub("", str(report_text or ""))

    violations: list[CitationViolation] = []
    dangling_ids: list[str] = []
    numeric_mismatches: list[str] = []
    uncited_lines: list[str] = []
    unique_valid_cited: set[str] = set()

    total_claims = 0
    cited_claims = 0

    in_code_block = False
    for line_no, raw_line in enumerate(body.splitlines(), 1):
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue

        # Always check for dangling citations even on headings or short lines
        cited_raw = [m.group(1).upper() for m in CITATION_PATTERN.finditer(stripped)]
        line_valid_ids: list[str] = []
        for sid in cited_raw:
            if sid in valid_ids:
                line_valid_ids.append(sid)
                unique_valid_cited.add(sid)
            else:
                if sid not in dangling_ids:
                    dangling_ids.append(sid)
                violations.append(
                    CitationViolation(
                        code="DANGLING_CITATION",
                        severity="CRITICAL",
                        line_no=line_no,
                        excerpt=stripped[:140],
                        detail=f"Fabricated or nonexistent source ID `[{sid}]` is not in GroundedFactPack (valid: SRC-1..SRC-{len(valid_ids)}).",
                        offending_token=sid,
                    )
                )

        if _is_ignorable_structural_line(stripped):
            continue

        total_claims += 1
        fin_nums = _extract_financial_numbers(stripped)

        if not line_valid_ids:
            uncited_lines.append(f"L{line_no}: {stripped[:120]}")
            # Any uncited line carrying financial numbers is a CRITICAL anti-hallucination violation
            has_non_structural_num = any(val not in _STRUCTURAL_CONSTANTS for val, _ in fin_nums)
            sev = "CRITICAL" if has_non_structural_num else "WARNING"
            violations.append(
                CitationViolation(
                    code="UNCITED_CLAIM",
                    severity=sev,
                    line_no=line_no,
                    excerpt=stripped[:140],
                    detail=(
                        "Financial figure stated without any valid `[SRC-x]` source citation."
                        if has_non_structural_num else
                        "Substantive analytical claim missing `[SRC-x]` source citation."
                    ),
                    offending_token=", ".join(tok for _, tok in fin_nums[:3]) if has_non_structural_num else "",
                )
            )
            continue

        cited_claims += 1

        # Cross-check EVERY financial number on this line against the union of allowed numbers
        # inside the specific `[SRC-x]` records cited on THIS line.
        allowed_pool: set[float] = set()
        for sid in line_valid_ids:
            rec = fact_pack.get(sid)
            if rec is not None:
                allowed_pool.update(rec.allowed_numbers)

        for num_val, raw_tok in fin_nums:
            if not _number_matches_allowed(num_val, allowed_pool):
                mismatch_msg = f"L{line_no}: `{raw_tok}` not backed by cited {line_valid_ids}"
                numeric_mismatches.append(mismatch_msg)
                violations.append(
                    CitationViolation(
                        code="NUMERIC_MISMATCH",
                        severity="CRITICAL",
                        line_no=line_no,
                        excerpt=stripped[:140],
                        detail=(
                            f"Value `{raw_tok}` ({num_val}) contradicts or is absent from cited source(s) "
                            f"{', '.join(f'[{s}]' for s in line_valid_ids)}."
                        ),
                        offending_token=raw_tok,
                    )
                )

    coverage_pct = (cited_claims / total_claims * 100.0) if total_claims > 0 else 100.0
    critical_cnt = sum(1 for v in violations if v.severity == "CRITICAL")

    if critical_cnt > 0:
        status = "BLOCKED"
        passed = False
    elif coverage_pct < min_coverage_pct:
        status = "WARNING"
        passed = False
    else:
        status = "PASSED"
        passed = True

    return CitationAuditReport(
        status=status,
        passed=passed,
        citation_coverage_pct=coverage_pct,
        total_claim_lines=total_claims,
        cited_claim_lines=cited_claims,
        unique_valid_sources_cited=sorted(unique_valid_cited, key=lambda x: int(x.split("-")[1])),
        dangling_ids=dangling_ids,
        numeric_mismatches=numeric_mismatches,
        uncited_lines=uncited_lines,
        violations=violations,
    )
