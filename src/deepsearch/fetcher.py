"""ContentFetcher — unified URL content fetching with auto-fallback.

Encapsulates all URL retrieval logic. The model no longer needs to choose
between ddg fetch_content, http_request, or opencli — it just says
"fetch this URL" and ContentFetcher handles the rest.

Fallback chain (configurable per domain):
    opencli → tavily extract → ddg fetch_content → http_request

Each attempt is recorded in ResearchState to prevent duplicates.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from .state import ResearchState, SourceDigest


@dataclass
class FetchResult:
    """Result of a fetch operation."""

    success: bool
    content: str
    digest: SourceDigest | None = None
    error: str | None = None


class ContentFetcher:
    """Fetch URL content with automatic fallback and compression."""

    def __init__(
        self,
        tools: dict[str, Any],
        state: ResearchState,
        llm_client: Any,
    ):
        self.tools = tools
        self.state = state
        self.llm_client = llm_client

    async def fetch(self, url: str) -> FetchResult:
        """Fetch content for a URL.

        1. Check ResearchState for cached result or permanent failure.
        2. Try methods in priority order.
        3. Record attempts in ResearchState.
        4. If successful, compress into SourceDigest and cache.
        """
        # 1. Check state
        record = self.state.urls.get(url)
        if record is not None:
            if record.permanent_failure:
                return FetchResult(
                    success=False,
                    content="",
                    error=f"Previously failed: {record.error}",
                )
            if record.success:
                digest = self.state.get_source(url)
                if digest is not None:
                    return FetchResult(
                        success=True,
                        content=digest.to_context(),
                        digest=digest,
                    )

        # 2. Try methods in priority order
        methods = self._method_chain(url)
        last_error = ""
        for method_name, method in methods:
            try:
                raw = await method(url)
                success = raw.get("success", False)
                content = raw.get("content", "")
                error = raw.get("error")
                self.state.record_fetch_attempt(url, method_name, success, error)
                if success:
                    # 3. Compress into SourceDigest
                    digest = await self._compress(url, content)
                    self.state.add_source(digest)
                    return FetchResult(
                        success=True,
                        content=digest.to_context(),
                        digest=digest,
                    )
                last_error = error or ""
            except Exception as exc:
                last_error = str(exc)
                self.state.record_fetch_attempt(url, method_name, False, last_error)

        return FetchResult(
            success=False,
            content="",
            error=f"All methods failed. Last: {last_error}",
        )

    def _method_chain(self, url: str) -> list[tuple[str, Any]]:
        """Return ordered list of (method_name, callable) for this URL."""
        domain = urlparse(url).netloc.lower()

        # Default chain
        chain: list[tuple[str, Any]] = [
            ("opencli", self._try_opencli),
            ("tavily", self._try_tavily),
            ("ddg", self._try_ddg),
            ("http", self._try_http),
        ]

        # Domain-specific overrides
        if any(d in domain for d in ("arxiv.org", "github.com", "raw.githubusercontent")):
            # Direct HTTP works well for these
            chain = [
                ("http", self._try_http),
                ("opencli", self._try_opencli),
                ("tavily", self._try_tavily),
                ("ddg", self._try_ddg),
            ]

        return chain

    # --- Individual fetch methods ---

    async def _try_opencli(self, url: str) -> dict[str, Any]:
        tool = self.tools.get("opencli")
        if tool is None:
            return {"success": False, "error": "opencli tool not available"}

        site = self._infer_site(url)
        try:
            result = await tool.invoke(
                {
                    "site": site,
                    "command": "download",
                    "args": ["--url", url, "--format", "md"],
                },
                None,
            )
            # OpenCLI download returns a dict with downloaded_files
            if isinstance(result, dict):
                files = result.get("downloaded_files", [])
                if files:
                    content = files[0].get("content", "")
                    if content:
                        return {"success": True, "content": content}
                stdout = result.get("stdout", "")
                if stdout:
                    return {"success": True, "content": stdout}
            return {"success": False, "error": "opencli returned no content"}
        except Exception as exc:
            return {"success": False, "error": f"opencli failed: {exc}"}

    async def _try_tavily(self, url: str) -> dict[str, Any]:
        tool = self.tools.get("tavily")
        if tool is None:
            return {"success": False, "error": "tavily tool not available"}
        # Tavily search tool can fetch content via search + include_raw_content
        try:
            result = await tool.invoke(
                {"query": url, "max_results": 1, "include_raw_content": True},
                None,
            )
            if isinstance(result, dict):
                results = result.get("results", [])
                if results and isinstance(results, list):
                    raw = results[0].get("raw_content", "")
                    if raw:
                        return {"success": True, "content": raw}
            return {"success": False, "error": "tavily returned no content"}
        except Exception as exc:
            return {"success": False, "error": f"tavily failed: {exc}"}

    async def _try_ddg(self, url: str) -> dict[str, Any]:
        tool = self.tools.get("ddg")
        if tool is None:
            return {"success": False, "error": "ddg tool not available"}
        try:
            result = await tool.invoke(
                {"action": "fetch_content", "url": url},
                None,
            )
            if isinstance(result, dict):
                content = result.get("content", "")
                if content:
                    return {"success": True, "content": content}
            return {"success": False, "error": "ddg returned no content"}
        except Exception as exc:
            return {"success": False, "error": f"ddg failed: {exc}"}

    async def _try_http(self, url: str) -> dict[str, Any]:
        tool = self.tools.get("http")
        if tool is None:
            return {"success": False, "error": "http tool not available"}
        try:
            result = await tool.invoke(
                {"url": url, "method": "GET"},
                None,
            )
            if isinstance(result, dict):
                content = result.get("content", "") or result.get("body", "")
                if content:
                    return {"success": True, "content": content}
            if isinstance(result, str) and result:
                return {"success": True, "content": result}
            return {"success": False, "error": "http returned no content"}
        except Exception as exc:
            return {"success": False, "error": f"http failed: {exc}"}

    # --- Compression ---

    async def _compress(self, url: str, content: str) -> SourceDigest:
        """Compress raw content into a SourceDigest."""
        # Short content: simple extraction
        if len(content) < 2000:
            return self._simple_digest(url, content)

        # Long content: use LLM to extract key info
        prompt = (
            f"Extract structured information from this web page.\n\n"
            f"URL: {url}\n"
            f"Content (first 6000 chars):\n{content[:6000]}\n\n"
            f"Output JSON with keys: title, key_claims (list), "
            f"quotes (list of {{text, context}}), date, author"
        )
        try:
            response = await self.llm_client.complete(prompt, max_tokens=800)
            parsed = json.loads(response)
            return SourceDigest(
                url=url,
                title=parsed.get("title", ""),
                key_claims=parsed.get("key_claims", []),
                quotes=[
                    {"text": q.get("text", ""), "context": q.get("context", "")}
                    for q in parsed.get("quotes", [])
                ],
                credibility=self._score_credibility(url, parsed.get("date")),
                date=parsed.get("date"),
                fetch_method="compressed",
            )
        except Exception:
            # Fallback to simple digest if LLM compression fails
            return self._simple_digest(url, content)

    def _simple_digest(self, url: str, content: str) -> SourceDigest:
        """Create a basic digest without LLM."""
        lines = content.strip().splitlines()
        title = lines[0] if lines else ""
        # Extract first few non-empty lines as key claims
        claims = [line.strip() for line in lines[1:6] if line.strip()]
        return SourceDigest(
            url=url,
            title=title[:200],
            key_claims=claims[:3],
            credibility=self._score_credibility(url),
            fetch_method="simple",
        )

    # --- Helpers ---

    @staticmethod
    def _infer_site(url: str) -> str:
        """Infer opencli site name from URL domain."""
        domain = urlparse(url).netloc.lower()
        if "weixin" in domain or "mp.weixin.qq" in domain:
            return "weixin"
        if "zhihu" in domain:
            return "zhihu"
        if "github" in domain:
            return "github"
        if "bilibili" in domain:
            return "bilibili"
        if "xiaohongshu" in domain:
            return "xiaohongshu"
        return "generic"

    @staticmethod
    def _score_credibility(url: str, date_str: str | None = None) -> float:
        """Score URL credibility (0.0–1.0) based on domain, HTTPS, and date freshness."""
        score = 0.5
        domain = urlparse(url).netloc.lower()

        # Domain-based scoring
        high_trust_tlds = {".edu", ".gov", ".ac.uk", ".ac.jp", ".ac.cn", ".mil"}
        high_trust_domains = {
            "arxiv.org", "wikipedia.org", "github.com",
            "nature.com", "science.org", "ieee.org", "acm.org",
            "springer.com", "elsevier.com", "pubmed.ncbi.nlm.nih.gov",
            "who.int", "un.org", "worldbank.org",
        }
        medium_trust_domains = {
            "reuters.com", "bloomberg.com", "ft.com", "wsj.com",
            "nytimes.com", "guardian.com", "bbc.com", "cnn.com",
            "techcrunch.com", "theverge.com", "wired.com",
        }
        low_trust_patterns = [
            "blog", "forum", "reddit", "quora", "medium",
            "pinterest", "facebook", "twitter", "x.com",
            "tiktok", "youtube", "bilibili",
        ]

        if any(domain.endswith(tld) for tld in high_trust_tlds):
            score += 0.25
        elif any(domain.endswith(d) or domain == d for d in high_trust_domains):
            score += 0.2
        elif any(domain.endswith(d) or domain == d for d in medium_trust_domains):
            score += 0.1
        elif any(p in domain for p in low_trust_patterns):
            score -= 0.15

        # HTTPS bonus
        if url.startswith("https://"):
            score += 0.05

        # Date freshness (if available)
        if date_str:
            try:
                from datetime import datetime, timezone
                # Try common formats
                for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d %b %Y", "%b %d, %Y"):
                    try:
                        dt = datetime.strptime(date_str, fmt)
                        age_days = (datetime.now(timezone.utc) - dt.replace(tzinfo=timezone.utc)).days
                        if age_days < 30:
                            score += 0.05
                        elif age_days > 365:
                            score -= 0.05
                        break
                    except ValueError:
                        continue
            except Exception:
                pass

        return max(0.0, min(1.0, score))
