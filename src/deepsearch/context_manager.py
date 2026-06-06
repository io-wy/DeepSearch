"""ContextManager — dynamic context budget allocation and information layering.

Partitions the context window into zones:
    system_base | notes | sources | archive | recent | input | reserve

Ensures messages stay within budget by compressing/dropping lower-priority
content first. Injects ResearchState data into system prompt.
"""

from __future__ import annotations

from typing import Any

from .state import ResearchState

# Budget allocation (characters)
_BUDGET = {
    "system_base": 2000,
    "notes": 4000,
    "sources": 4000,
    "archive": 4000,
    "recent": 6000,
    "input": 1500,
    "reserve": 500,
}
_TOTAL_BUDGET = sum(_BUDGET.values())  # 24000


class ContextManager:
    """Manage context window budget and information layering."""

    def __init__(self, state: ResearchState):
        self.state = state

    def prepare_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Reassemble messages with injected state data, staying within budget."""
        # 1. Separate system messages from conversation
        system_msgs: list[dict[str, Any]] = [
            m for m in messages if m.get("role") == "system"
        ]
        rest: list[dict[str, Any]] = [
            m for m in messages if m.get("role") != "system"
        ]

        # 2. Inject research notes
        notes_fragment = self.state.notes.to_fragment()
        if notes_fragment:
            system_msgs.append(
                {
                    "role": "system",
                    "content": f"[Research Notes]\n{notes_fragment}",
                }
            )

        # 3. Inject top source digests
        source_fragments: list[str] = []
        # Sort by credibility, take top N that fit budget
        sorted_sources = sorted(
            self.state.sources, key=lambda s: s.credibility, reverse=True
        )
        for src in sorted_sources:
            frag = src.to_context()
            source_fragments.append(frag)
        if source_fragments:
            system_msgs.append(
                {
                    "role": "system",
                    "content": "[Sources Reviewed]\n" + "\n\n".join(source_fragments),
                }
            )

        # 4. Inject latest archive summary
        if self.state.archives:
            archive = self.state.archives[-1]
            system_msgs.append(
                {
                    "role": "system",
                    "content": f"[Earlier Rounds Summary]\n{archive.summary}",
                }
            )

        # 5. Keep recent complete turns within budget
        recent = self._keep_recent(rest, _BUDGET["recent"])

        # 6. Enforce total budget: if over, trim sources first
        combined = system_msgs + recent
        total_chars = self._count_chars(combined)
        if total_chars > _TOTAL_BUDGET:
            combined = self._trim_to_budget(combined, _TOTAL_BUDGET)

        return combined

    def _keep_recent(
        self, messages: list[dict[str, Any]], budget: int
    ) -> list[dict[str, Any]]:
        """Keep the most recent complete conversation turns.

        A turn = [assistant (optional tool_calls)] + [user/tool results].
        Never splits a tool_call / tool_result pair.
        """
        turns = self._group_into_turns(messages)
        kept: list[dict[str, Any]] = []
        for turn in reversed(turns):
            turn_chars = self._count_chars(turn)
            kept_chars = self._count_chars(kept)
            if kept_chars + turn_chars > budget:
                break
            kept = turn + kept
        return kept

    def _group_into_turns(
        self, messages: list[dict[str, Any]]
    ) -> list[list[dict[str, Any]]]:
        """Group messages into conversation turns."""
        turns: list[list[dict[str, Any]]] = []
        i = len(messages) - 1
        while i >= 0:
            # Collect user/tool messages at end of turn
            tail: list[dict[str, Any]] = []
            while i >= 0 and messages[i].get("role") in ("user", "tool"):
                tail.append(messages[i])
                i -= 1
            # Collect assistant message before this block
            head: list[dict[str, Any]] = []
            while i >= 0 and messages[i].get("role") == "assistant":
                head.append(messages[i])
                i -= 1
            turn = head + list(reversed(tail))
            turns.append(turn)
        # turns is reversed (newest first); caller reverses again
        return list(reversed(turns))

    def _trim_to_budget(
        self, messages: list[dict[str, Any]], budget: int
    ) -> list[dict[str, Any]]:
        """Trim messages to fit budget, dropping low-priority content first."""
        # Separate system and non-system
        system_msgs = [m for m in messages if m.get("role") == "system"]
        rest = [m for m in messages if m.get("role") != "system"]

        # Try dropping source summaries first
        system_without_sources = [
            m
            for m in system_msgs
            if not str(m.get("content", "")).startswith("[Sources Reviewed]")
        ]
        if self._count_chars(system_without_sources + rest) <= budget:
            return system_without_sources + rest

        # Try dropping archive too
        system_minimal = [
            m
            for m in system_without_sources
            if not str(m.get("content", "")).startswith("[Earlier Rounds Summary]")
        ]
        if self._count_chars(system_minimal + rest) <= budget:
            return system_minimal + rest

        # Fall back to hard truncation of non-system messages
        recent = self._keep_recent(rest, budget - self._count_chars(system_minimal))
        return system_minimal + recent

    @staticmethod
    def _count_chars(messages: list[dict[str, Any]]) -> int:
        return sum(len(str(m.get("content", ""))) for m in messages)

    async def archive_if_needed(
        self, messages: list[dict[str, Any]], current_step: int, llm_client: Any
    ) -> None:
        """Archive conversation history every N steps."""
        archive_interval = 5
        if current_step > 0 and current_step % archive_interval == 0:
            summary = await self._summarize_history(messages, llm_client)
            start_round = max(0, current_step - archive_interval)
            self.state.archive_rounds(start_round, current_step, summary)

    @staticmethod
    async def _summarize_history(
        messages: list[dict[str, Any]], llm_client: Any
    ) -> str:
        """Summarize conversation history using a cheap LLM call."""
        # Extract tool results and assistant text
        content_parts: list[str] = []
        for m in messages:
            role = m.get("role", "")
            text = str(m.get("content", ""))
            if role == "tool" and text:
                content_parts.append(f"[Tool result] {text[:500]}")
            elif role == "assistant" and text:
                content_parts.append(f"[Assistant] {text[:500]}")
        content = "\n".join(content_parts[-20:])  # last 20 entries
        if not content:
            return ""

        prompt = (
            "Summarize the research progress so far in 3-5 bullet points. "
            "Focus on what was searched, what was found, and what's still needed.\n\n"
            f"{content[:3000]}"
        )
        try:
            summary = await llm_client.complete(prompt, max_tokens=300)
            return summary.strip()
        except Exception:
            return "[Summary unavailable]"
