"""DuckDuckGo search tool — uses duckduckgo-search library.

No hardcoded HTML parsing. The library handles markup changes and anti-bot.
Provides ``search`` and ``fetch_content``.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx
from ddgs import DDGS
from openagents.interfaces.tool import ToolPlugin

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_S = 15
_MAX_RETRIES = 2

# Domain credibility tiers (higher = more credible)
_HIGH_TRUST_TLDS = {".edu", ".gov", ".ac.uk", ".ac.jp", ".ac.cn"}
_HIGH_TRUST_DOMAINS = {
    "arxiv.org",
    "wikipedia.org",
    "github.com",
    "stackoverflow.com",
    "nature.com",
    "science.org",
    "ieee.org",
    "acm.org",
    "springer.com",
}
_LOW_TRUST_PATTERNS = [
    r"blog\.",
    r"forum\.",
    r"reddit\.",
    r"quora\.",
    r"medium\.",
    r"pinterest\.",
    r"facebook\.",
    r"twitter\.",
    r"x\.",
    r"tiktok\.",
    r"youtube\.",
]


def _score_result(url: str, snippet: str, rank: int, total: int) -> float:
    """Score result credibility (0.0–1.0)."""
    import urllib.parse as _urlparse

    score = 0.5
    try:
        domain = _urlparse.urlparse(url).netloc.lower().lstrip("www.")
    except Exception:
        return score

    if any(domain.endswith(tld) for tld in _HIGH_TRUST_TLDS):
        score += 0.25
    if any(domain.endswith(d) or domain == d for d in _HIGH_TRUST_DOMAINS):
        score += 0.2

    for pattern in _LOW_TRUST_PATTERNS:
        if re.search(pattern, domain):
            score -= 0.15
            break

    if url.startswith("https://"):
        score += 0.05
    if total > 1:
        score += 0.05 * (1 - rank / total)
    if len(snippet) > 200:
        score += 0.05

    return max(0.0, min(1.0, score))


class DuckDuckGoSearchTool(ToolPlugin):
    """DuckDuckGo search and fetch content.

    Uses ``duckduckgo-search`` library — no hardcoded HTML parsing.
    The library handles markup changes and anti-bot strategies.

    Usage:
        ``{"id": "ddg", "impl": "deepsearch.tools.ddg_search.DuckDuckGoSearchTool"}``

    Search: ``{"action": "search", "query": "...", "count": 5}``
    Fetch:  ``{"action": "fetch_content", "url": "..."}``
    """

    name = "ddg_search"
    description = (
        "Search DuckDuckGo or fetch page content. "
        "Actions: search(query, count=5) or fetch_content(url). "
        "Returns title, url, snippet, and quality score for each result."
    )
    durable_idempotent = True

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config=config or {})

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["search", "fetch_content"],
                    "description": "search for web results or fetch_content for page text",
                },
                "query": {
                    "type": "string",
                    "description": "Search query (required for action=search)",
                },
                "url": {
                    "type": "string",
                    "description": "Page URL to fetch (required for action=fetch_content)",
                },
                "count": {
                    "type": "integer",
                    "description": "Max results for search",
                    "default": 5,
                },
            },
            "required": ["action"],
        }

    async def invoke(self, params: dict[str, Any], context: Any) -> Any:
        action = str(params.get("action", "")).strip().lower()
        if action == "search":
            return await self._do_search(params)
        if action == "fetch_content":
            return await self._do_fetch(params)
        raise ValueError(f"Unknown action: {action}. Use 'search' or 'fetch_content'.")

    async def _do_search(self, params: dict[str, Any]) -> dict[str, Any]:
        query = str(params.get("query") or "").strip()
        if not query:
            raise ValueError("'query' is required for search")
        count = int(params.get("count", 5))

        try:
            with DDGS() as ddgs:
                raw_results = list(ddgs.text(query, max_results=count))
        except Exception as exc:
            logger.warning("DDG search failed: %s", exc)
            raise RuntimeError(f"DuckDuckGo search failed: {exc}") from exc

        scored = []
        for i, r in enumerate(raw_results):
            score = _score_result(r.get("href", ""), r.get("body", ""), i, len(raw_results))
            scored.append({
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "snippet": r.get("body", ""),
                "score": round(score, 3),
            })

        scored.sort(key=lambda x: x["score"], reverse=True)

        return {
            "query": query,
            "count": len(scored),
            "results": scored,
        }

    async def _do_fetch(self, params: dict[str, Any]) -> dict[str, Any]:
        url = str(params.get("url") or "").strip()
        if not url:
            raise ValueError("'url' is required for fetch_content")

        async with httpx.AsyncClient(timeout=httpx.Timeout(_DEFAULT_TIMEOUT_S), follow_redirects=True) as client:
            try:
                resp = await client.get(url)
                resp.raise_for_status()
                text = resp.text
            except Exception as exc:
                raise RuntimeError(
                    f"[PERMANENT FAILURE] Cannot fetch {url}: {exc}. "
                    f"Do NOT retry this URL. Search for alternative sources instead."
                ) from exc

        # Simple HTML-to-text
        text = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r'<[^>]+>', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        if len(text) > 8_000:
            text = text[:4_000] + "\n\n... [content truncated] ...\n\n" + text[-4_000:]

        return {
            "url": url,
            "content": text,
            "length": len(text),
        }
