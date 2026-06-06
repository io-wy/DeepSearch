"""CitationVerifier — verify that citations in the output match actual sources.

Scans the final report for citations like:
    [Source: title](url) — 第N段，原文："exact snippet"

Validates:
1. URL exists in ResearchState.sources
2. The quoted snippet appears in the source content
3. Reports unverifiable citations
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .state import ResearchState, SourceDigest


# Match: [Source: ...](url) — ...原文："snippet"
_CITATION_RE = re.compile(
    r'\[Source:[^\]]*\]\((?P<url>[^)]+)\)'
    r'[^"]*原文[：:]\s*["""\']?(?P<snippet>[^"""\']+)["""\']?',
    re.UNICODE,
)

# Fallback: simpler [text](url) citations
_SIMPLE_CITATION_RE = re.compile(
    r'\[([^\]]+)\]\((?P<url>[^)]+)\)',
)


@dataclass
class CitationCheck:
    """Result of checking one citation."""

    url: str
    snippet: str
    found_in_sources: bool = False
    snippet_verified: bool = False
    source_title: str = ""
    note: str = ""


@dataclass
class VerificationReport:
    """Complete verification report."""

    total: int = 0
    verified: int = 0
    unverified: int = 0
    missing_sources: int = 0
    checks: list[CitationCheck] = field(default_factory=list)

    def to_text(self) -> str:
        """Format as human-readable text."""
        if not self.checks:
            return ""
        lines = ["\n--- Citation Verification ---"]
        lines.append(f"Total: {self.total} | Verified: {self.verified} | Unverified: {self.unverified}")
        for c in self.checks:
            status = "✓" if c.snippet_verified else "✗"
            lines.append(f"{status} [{c.source_title or c.url[:50]}] {c.note}")
        return "\n".join(lines)


class CitationVerifier:
    """Verify citations in research output."""

    def __init__(self, state: ResearchState):
        self.state = state

    def verify(self, text: str) -> VerificationReport:
        """Scan text and verify all citations."""
        report = VerificationReport()
        seen: set[tuple[str, str]] = set()

        for match in _CITATION_RE.finditer(text):
            url = match.group("url").strip()
            snippet = match.group("snippet").strip()
            key = (url, snippet)
            if key in seen:
                continue
            seen.add(key)
            check = self._check_one(url, snippet)
            report.checks.append(check)
            report.total += 1
            if check.snippet_verified:
                report.verified += 1
            else:
                report.unverified += 1
                if not check.found_in_sources:
                    report.missing_sources += 1

        # Also check simple [text](url) citations if no detailed citations found
        if report.total == 0:
            for match in _SIMPLE_CITATION_RE.finditer(text):
                url = match.group("url").strip()
                if not url.startswith(("http://", "https://")):
                    continue
                key = (url, "")
                if key in seen:
                    continue
                seen.add(key)
                check = self._check_one(url, "")
                report.checks.append(check)
                report.total += 1
                if check.found_in_sources:
                    report.verified += 1
                else:
                    report.unverified += 1

        return report

    def _check_one(self, url: str, snippet: str) -> CitationCheck:
        """Check a single citation."""
        check = CitationCheck(url=url, snippet=snippet)

        # Find source
        source = self.state.get_source(url)
        if source is None:
            # Try fuzzy match on URL without trailing slashes or params
            clean_url = url.rstrip("/").split("?")[0]
            for s in self.state.sources:
                if s.url.rstrip("/").split("?")[0] == clean_url:
                    source = s
                    break

        if source is None:
            check.note = "Source not found in fetched URLs"
            return check

        check.found_in_sources = True
        check.source_title = source.title or url[:50]

        if not snippet:
            check.snippet_verified = True
            check.note = "URL verified (no snippet to check)"
            return check

        # Check if snippet exists in source content
        # Search in key_claims and quotes
        all_text = " ".join(source.key_claims)
        for q in source.quotes:
            all_text += " " + q.get("text", "")

        # Normalize for comparison
        norm_snippet = self._normalize(snippet)
        norm_text = self._normalize(all_text)

        if norm_snippet in norm_text:
            check.snippet_verified = True
            check.note = "Snippet verified"
        else:
            # Try partial match (at least 3 words)
            words = norm_snippet.split()
            if len(words) >= 3:
                partial = " ".join(words[:3])
                if partial in norm_text:
                    check.snippet_verified = True
                    check.note = "Partial snippet verified (first 3 words match)"
                else:
                    check.note = "Snippet not found in source content"
            else:
                check.note = "Snippet not found in source content"

        return check

    @staticmethod
    def _normalize(text: str) -> str:
        """Normalize text for comparison."""
        text = text.lower()
        # Remove punctuation except alphanumeric and spaces
        text = re.sub(r"[^\w\s]", "", text)
        # Collapse whitespace
        text = " ".join(text.split())
        return text
