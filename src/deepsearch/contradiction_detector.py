"""ContradictionDetector — detect conflicts between sources.

Lightweight detection based on keyword overlap and polarity indicators.
Heavy lifting is done by the LLM during synthesis (prompted to flag conflicts).
This module provides a pre-filter to surface potential contradictions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .state import ResearchState


# Polarity indicators: word -> (antonym, direction)
_POLARITY_PAIRS = [
    ("increase", "decrease"),
    ("rise", "fall"),
    ("grow", "shrink"),
    ("good", "bad"),
    ("positive", "negative"),
    ("benefit", "harm"),
    ("support", "oppose"),
    ("agree", "disagree"),
    ("success", "failure"),
    ("safe", "dangerous"),
    ("effective", "ineffective"),
    ("proven", "unproven"),
    ("true", "false"),
    ("yes", "no"),
    ("can", "cannot"),
    ("will", "will not"),
    ("is", "is not"),
    ("are", "are not"),
    ("has", "has no"),
    ("more", "less"),
    ("better", "worse"),
    ("faster", "slower"),
    ("higher", "lower"),
    ("stronger", "weaker"),
    ("easier", "harder"),
    ("cheaper", "expensive"),
]


@dataclass
class Contradiction:
    """A detected contradiction between two claims."""

    claim_a: str
    source_a: str
    claim_b: str
    source_b: str
    reason: str


@dataclass
class ContradictionReport:
    """Report of all detected contradictions."""

    contradictions: list[Contradiction] = field(default_factory=list)

    def to_text(self) -> str:
        if not self.contradictions:
            return ""
        lines = ["\n--- Potential Contradictions ---"]
        for i, c in enumerate(self.contradictions, 1):
            lines.append(f"{i}. {c.reason}")
            lines.append(f"   A: {c.claim_a[:80]}... [{c.source_a}]")
            lines.append(f"   B: {c.claim_b[:80]}... [{c.source_b}]")
        return "\n".join(lines)


class ContradictionDetector:
    """Detect contradictions between source claims."""

    def __init__(self, state: ResearchState):
        self.state = state

    def detect(self) -> ContradictionReport:
        """Scan sources for potential contradictions."""
        report = ContradictionReport()
        claims = self._extract_claims()
        if len(claims) < 2:
            return report

        # Check pairs for polarity conflicts
        for i, (claim_a, source_a) in enumerate(claims):
            for claim_b, source_b in claims[i + 1 :]:
                if source_a == source_b:
                    continue  # Skip same-source pairs
                reason = self._check_conflict(claim_a, claim_b)
                if reason:
                    report.contradictions.append(
                        Contradiction(
                            claim_a=claim_a,
                            source_a=source_a,
                            claim_b=claim_b,
                            source_b=source_b,
                            reason=reason,
                        )
                    )

        return report

    def _extract_claims(self) -> list[tuple[str, str]]:
        """Extract (claim, source_url) pairs from all sources."""
        claims: list[tuple[str, str]] = []
        for source in self.state.sources:
            for claim in source.key_claims:
                if claim.strip():
                    claims.append((claim.strip(), source.url))
        return claims

    @staticmethod
    def _check_conflict(claim_a: str, claim_b: str) -> str:
        """Check if two claims contradict. Returns reason or empty string."""
        a_norm = ContradictionDetector._normalize(claim_a)
        b_norm = ContradictionDetector._normalize(claim_b)

        # Skip if too dissimilar (no shared keywords)
        a_words = set(a_norm.split())
        b_words = set(b_norm.split())
        if not a_words & b_words:
            return ""

        # Check polarity pairs
        for w1, w2 in _POLARITY_PAIRS:
            if (w1 in a_norm and w2 in b_norm) or (w2 in a_norm and w1 in b_norm):
                return f"Polarity conflict: '{w1}' vs '{w2}'"

        # Check negation patterns
        negation_patterns = [
            (r"\b(not|no|never|none)\b.*\b(\w+)\b", r"\b\2\b"),
            (r"\b(\w+)\b", r"\b(not|no|never|none)\b.*\b\1\b"),
        ]
        for pat_a, pat_b in negation_patterns:
            for match in re.finditer(pat_a, a_norm):
                keyword = match.group(2) if match.lastindex >= 2 else match.group(1)
                if len(keyword) > 3 and re.search(rf"\b{re.escape(keyword)}\b", b_norm):
                    # Check if b has negation around the same keyword
                    if re.search(rf"\b(not|no|never)\b.*\b{re.escape(keyword)}\b", b_norm):
                        return f"Negation conflict around '{keyword}'"

        return ""

    @staticmethod
    def _normalize(text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        text = " ".join(text.split())
        return text
