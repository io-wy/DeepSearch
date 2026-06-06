"""ResearchState — ground truth for research session state.

Stores: search history, URL fetch history, source digests, research notes,
and conversation archives. Serialized into ctx.state["research_state"].
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .plan import ResearchPlan


# Common English stopwords for query normalization
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "shall", "can", "need", "dare",
    "ought", "used", "to", "of", "in", "for", "on", "with", "at", "by",
    "from", "as", "into", "through", "during", "before", "after", "above",
    "below", "between", "under", "and", "but", "or", "yet", "so", "if",
    "because", "although", "though", "while", "where", "when", "that",
    "which", "who", "whom", "whose", "what", "this", "these", "those",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
    "us", "them", "my", "your", "his", "its", "our", "their",
}


@dataclass
class UrlRecord:
    """Record of attempts to fetch a URL."""

    url: str
    methods_attempted: list[str] = field(default_factory=list)
    success: bool = False
    error: str | None = None
    permanent_failure: bool = False
    timestamp: float = 0.0


@dataclass
class Quote:
    """A quotable snippet from a source."""

    text: str
    context: str = ""  # surrounding context


@dataclass
class SourceDigest:
    """Compressed representation of a source."""

    url: str
    title: str = ""
    key_claims: list[str] = field(default_factory=list)
    quotes: list[Quote] = field(default_factory=list)
    credibility: float = 0.5
    date: str | None = None
    fetch_method: str = ""

    def to_context(self) -> str:
        """Generate a concise text fragment for injection into messages."""
        lines = [f"[{self.title or 'Untitled'}]({self.url}) — cred={self.credibility:.2f}"]
        for claim in self.key_claims[:3]:
            lines.append(f"  - {claim}")
        return "\n".join(lines)


@dataclass
class ResearchNotes:
    """Running notes accumulated during research."""

    confirmed_facts: list[str] = field(default_factory=list)
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)

    def to_fragment(self) -> str:
        """Generate a text fragment for injection into system prompt."""
        parts: list[str] = []
        if self.confirmed_facts:
            parts.append("### Confirmed Facts")
            for fact in self.confirmed_facts[-5:]:  # last 5 only
                parts.append(f"- {fact}")
        if self.hypotheses:
            parts.append("\n### Hypotheses")
            for h in self.hypotheses[-3:]:
                status = h.get("status", "pending")
                parts.append(f"- [{status}] {h.get('text', '')}")
        if self.gaps:
            parts.append("\n### Gaps")
            for gap in self.gaps[:3]:
                parts.append(f"- {gap}")
        return "\n".join(parts) if parts else ""


@dataclass
class ConversationArchive:
    """Summary of archived conversation rounds."""

    round_start: int
    round_end: int
    summary: str


@dataclass
class ResearchState:
    """Ground-truth state for a research session.

    Serialized into ctx.state["research_state"] to survive across turns.
    """

    queries: set[str] = field(default_factory=set)
    urls: dict[str, UrlRecord] = field(default_factory=dict)
    sources: list[SourceDigest] = field(default_factory=list)
    notes: ResearchNotes = field(default_factory=ResearchNotes)
    archives: list[ConversationArchive] = field(default_factory=list)
    plan: ResearchPlan | None = None

    # --- Query methods ---

    def should_search(self, query: str) -> bool:
        """Return True if this query (or a near-duplicate) has not been executed."""
        normalized = self._normalize_query(query)
        return normalized not in self.queries

    def should_fetch(self, url: str) -> bool:
        """Return True if URL should be fetched.

        False if permanently failed. If previously succeeded, the caller
        should use get_source() instead.
        """
        record = self.urls.get(url)
        if record is None:
            return True
        if record.permanent_failure:
            return False
        return not record.success

    def get_source(self, url: str) -> SourceDigest | None:
        """Return cached digest for a URL, or None."""
        for s in self.sources:
            if s.url == url:
                return s
        return None

    def get_failed_error(self, url: str) -> str | None:
        """Return previous failure error for a URL, or None."""
        record = self.urls.get(url)
        if record and not record.success:
            return record.error
        return None

    # --- Recording methods ---

    def record_search(self, query: str) -> None:
        """Record that a search query was executed."""
        self.queries.add(self._normalize_query(query))

    def record_fetch_attempt(
        self,
        url: str,
        method: str,
        success: bool,
        error: str | None,
    ) -> None:
        """Record an attempt to fetch a URL."""
        if url not in self.urls:
            self.urls[url] = UrlRecord(url=url)
        record = self.urls[url]
        record.methods_attempted.append(method)
        record.timestamp = time.monotonic()
        if success:
            record.success = True
            record.error = None
        else:
            record.error = error
            record.permanent_failure = bool(
                error and any(code in error for code in ("403", "404", "410", "PERMANENT"))
            )

    def add_source(self, digest: SourceDigest) -> None:
        """Add or update a source digest."""
        for i, existing in enumerate(self.sources):
            if existing.url == digest.url:
                self.sources[i] = digest
                return
        self.sources.append(digest)

    def add_fact(self, fact: str) -> None:
        """Add a confirmed fact to notes."""
        if fact not in self.notes.confirmed_facts:
            self.notes.confirmed_facts.append(fact)

    def add_gap(self, gap: str) -> None:
        """Add a research gap to notes."""
        if gap not in self.notes.gaps:
            self.notes.gaps.append(gap)

    def archive_rounds(self, start: int, end: int, summary: str) -> None:
        """Archive a range of conversation rounds."""
        self.archives.append(ConversationArchive(start, end, summary))

    # --- Normalization ---

    @staticmethod
    def _normalize_query(query: str) -> str:
        """Normalize a search query for deduplication.

        Lowercase, strip punctuation, remove stopwords, sort keywords.
        """
        lowered = query.lower()
        # Remove punctuation except spaces
        cleaned = re.sub(r"[^\w\s]", " ", lowered)
        # Split and filter
        words = [w for w in cleaned.split() if w and w not in _STOPWORDS]
        # Sort for canonical form
        return " ".join(sorted(words))

    # --- Serialization ---

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain dict for JSON storage."""
        result: dict[str, Any] = {
            "queries": sorted(self.queries),
            "urls": {
                url: {
                    "url": r.url,
                    "methods_attempted": r.methods_attempted,
                    "success": r.success,
                    "error": r.error,
                    "permanent_failure": r.permanent_failure,
                    "timestamp": r.timestamp,
                }
                for url, r in self.urls.items()
            },
            "sources": [
                {
                    "url": s.url,
                    "title": s.title,
                    "key_claims": s.key_claims,
                    "quotes": [{"text": q.text, "context": q.context} for q in s.quotes],
                    "credibility": s.credibility,
                    "date": s.date,
                    "fetch_method": s.fetch_method,
                }
                for s in self.sources
            ],
            "notes": {
                "confirmed_facts": self.notes.confirmed_facts,
                "hypotheses": self.notes.hypotheses,
                "gaps": self.notes.gaps,
            },
            "archives": [
                {
                    "round_start": a.round_start,
                    "round_end": a.round_end,
                    "summary": a.summary,
                }
                for a in self.archives
            ],
        }
        if self.plan is not None:
            result["plan"] = self.plan.to_dict()
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchState:
        """Deserialize from plain dict."""
        state = cls()
        state.queries = set(data.get("queries", []))
        for url, rdata in data.get("urls", {}).items():
            state.urls[url] = UrlRecord(
                url=rdata.get("url", url),
                methods_attempted=list(rdata.get("methods_attempted", [])),
                success=bool(rdata.get("success", False)),
                error=rdata.get("error"),
                permanent_failure=bool(rdata.get("permanent_failure", False)),
                timestamp=float(rdata.get("timestamp", 0.0)),
            )
        for sdata in data.get("sources", []):
            state.sources.append(
                SourceDigest(
                    url=sdata.get("url", ""),
                    title=sdata.get("title", ""),
                    key_claims=list(sdata.get("key_claims", [])),
                    quotes=[
                        Quote(text=q.get("text", ""), context=q.get("context", ""))
                        for q in sdata.get("quotes", [])
                    ],
                    credibility=float(sdata.get("credibility", 0.5)),
                    date=sdata.get("date"),
                    fetch_method=sdata.get("fetch_method", ""),
                )
            )
        ndata = data.get("notes", {})
        state.notes = ResearchNotes(
            confirmed_facts=list(ndata.get("confirmed_facts", [])),
            hypotheses=list(ndata.get("hypotheses", [])),
            gaps=list(ndata.get("gaps", [])),
        )
        for adata in data.get("archives", []):
            state.archives.append(
                ConversationArchive(
                    round_start=int(adata.get("round_start", 0)),
                    round_end=int(adata.get("round_end", 0)),
                    summary=str(adata.get("summary", "")),
                )
            )
        plan_data = data.get("plan")
        if plan_data is not None:
            try:
                state.plan = ResearchPlan.from_dict(plan_data)
            except Exception:
                pass
        return state
