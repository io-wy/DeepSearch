"""Local runner for DeepSearch without SDK Runtime.

Two-agent pipeline:
  1. Planner (cheap model) → generates Research Plan
  2. Researcher (standard model) → executes plan, searches, analyzes, summarizes

Link mode (URLs detected): skip planner, go straight to researcher.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openagents.config.loader import load_config
from openagents.errors.exceptions import ConfigError
from openagents.interfaces.events import EventBusPlugin
from openagents.interfaces.runtime import (
    ErrorDetails,
    RunBudget,
    RunRequest,
    RunResult,
    RunUsage,
    StopReason,
)
from openagents.llm.registry import create_llm_client
from openagents.plugins.loader import (
    LoadedAgentPlugins,
    load_agent_plugins,
    load_events_plugin,
)

from .plan import ResearchPlan
from .state import ResearchState


_URL_RE = re.compile(r"https?://[^\s<>\"\']+", re.IGNORECASE)

_PLANNER_PROMPT = """\
You are a research planner. Analyze the user's question and output a structured research plan as JSON.

Analysis dimensions:
- Core intent (what exactly needs answering?)
- Sub-questions (what specific aspects to investigate?)
- Competing viewpoints (are there controversies?)
- Source types (academic, news, official docs, code repos?)
- Time sensitivity (is latest info critical?)

Output JSON format:
{
  "core_question": "Restated main question in one sentence",
  "items": [
    {
      "question": "Specific sub-question to investigate",
      "search_queries": ["query 1", "query 2"],
      "source_types": ["academic", "news", "official"]
    }
  ],
  "expected_output": "What the final report should cover, in 1-2 sentences"
}

Requirements:
- Output ONLY valid JSON. No markdown, no prose outside JSON.
- 2-5 items maximum. Each item must have at least 1 search query.
- search_queries should be specific and diverse (different angles).
- Keep it concise. No need to answer — just plan.
"""


def _extract_urls(text: str) -> list[str]:
    seen: set[str] = set()
    urls: list[str] = []
    for m in _URL_RE.finditer(text):
        url = m.group(0).rstrip(".,;:!?)")
        if url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


@dataclass
class _AgentBundle:
    agent: Any
    plugins: LoadedAgentPlugins
    llm_client: Any


class _SessionStore:
    def __init__(self) -> None:
        self._messages: dict[str, list[dict[str, Any]]] = {}
        self._artifacts: dict[str, list[Any]] = {}
        self._state: dict[str, dict[str, Any]] = {}

    async def load_messages(self, session_id: str) -> list[dict[str, Any]]:
        return list(self._messages.get(session_id, []))

    async def list_artifacts(self, session_id: str) -> list[Any]:
        return list(self._artifacts.get(session_id, []))

    def load_state(self, session_id: str) -> dict[str, Any]:
        return dict(self._state.get(session_id, {}))

    def save_state(self, session_id: str, state: dict[str, Any]) -> None:
        self._state[session_id] = dict(state)

    def save(
        self,
        session_id: str,
        *,
        messages: list[dict[str, Any]],
        artifacts: list[Any],
    ) -> None:
        self._messages[session_id] = list(messages)
        self._artifacts[session_id] = list(artifacts)


class DeepSearchRunner:
    def __init__(self, config_path: str | Path):
        self._config_path = Path(config_path)
        self._config = load_config(self._config_path)
        self._agents_by_id = {agent.id: agent for agent in self._config.agents}
        self._bundles: dict[str, _AgentBundle] = {}
        self._sessions = _SessionStore()
        self._event_bus: EventBusPlugin = load_events_plugin(self._config.events)

    def _ensure_bundle(self, agent_id: str) -> _AgentBundle:
        if agent_id in self._bundles:
            return self._bundles[agent_id]

        agent = self._agents_by_id.get(agent_id)
        if agent is None:
            raise ConfigError(
                f"Unknown agent id: '{agent_id}'",
                hint=f"Available: {sorted(self._agents_by_id)}",
            )
        if agent.llm is None:
            raise ConfigError(f"Agent '{agent_id}' has no llm configured")

        plugins = load_agent_plugins(agent)
        llm_client = create_llm_client(agent.llm)
        bundle = _AgentBundle(agent=agent, plugins=plugins, llm_client=llm_client)
        self._bundles[agent_id] = bundle
        return bundle

    def _default_budget(self, agent: Any) -> RunBudget:
        return RunBudget(
            max_steps=agent.runtime.max_steps,
            max_duration_ms=agent.runtime.step_timeout_ms,
            max_validation_retries=3,
        )

    async def _run_single(
        self,
        *,
        agent_id: str,
        session_id: str,
        input_text: str,
        system_prompt_fragments: list[str] | None = None,
        initial_state: dict[str, Any] | None = None,
    ) -> RunResult[str]:
        """Run a single agent. Returns RunResult."""
        bundle = self._ensure_bundle(agent_id)

        request = RunRequest(
            agent_id=agent_id,
            session_id=session_id,
            input_text=input_text,
            budget=self._default_budget(bundle.agent),
        )
        usage = RunUsage()

        # Initialize or restore ResearchState from session
        state: dict[str, Any]
        if initial_state is not None:
            state = dict(initial_state)
        else:
            saved_state = self._sessions.load_state(session_id)
            research_state = ResearchState()
            if saved_state and "research_state" in saved_state:
                try:
                    research_state = ResearchState.from_dict(saved_state["research_state"])
                except Exception:
                    pass
            state = {"research_state": research_state.to_dict()}

        context_assembler = bundle.plugins.context_assembler
        session_state = {"llm_client": bundle.llm_client}
        if context_assembler is not None:
            assembly = await context_assembler.assemble(
                request=request,
                session_state=session_state,
                session_manager=self._sessions,
            )
            transcript = assembly.transcript
            session_artifacts = assembly.session_artifacts
            assembly_metadata = assembly.metadata
        else:
            transcript = await self._sessions.load_messages(session_id)
            session_artifacts = await self._sessions.list_artifacts(session_id)
            assembly_metadata = {}

        pattern = bundle.plugins.pattern
        await pattern.setup(
            agent_id=agent_id,
            session_id=session_id,
            input_text=input_text,
            state=state,
            tools=bundle.plugins.tools,
            llm_client=bundle.llm_client,
            llm_options=bundle.agent.llm,
            event_bus=self._event_bus,
            transcript=transcript,
            session_artifacts=session_artifacts,
            assembly_metadata=assembly_metadata,
            run_request=request,
            tool_executor=bundle.plugins.tool_executor,
            usage=usage,
            artifacts=[],
        )

        context = pattern.context
        if context is None:
            raise RuntimeError("Pattern setup did not create a context")

        if system_prompt_fragments:
            context.system_prompt_fragments.extend(
                f for f in system_prompt_fragments if isinstance(f, str) and f.strip()
            )

        memory = bundle.plugins.memory
        if memory is not None:
            try:
                await memory.inject(context)
            except Exception:
                if getattr(bundle.agent.memory, "on_error", "fail") == "fail":
                    raise

        try:
            final_output = await pattern.execute()
        except Exception as exc:
            return RunResult(
                run_id=request.run_id,
                final_output=None,
                stop_reason=StopReason.FAILED,
                usage=usage,
                artifacts=list(context.artifacts),
                error_details=ErrorDetails.from_exception(exc),
                metadata={"agent_id": agent_id, "session_id": session_id},
            )

        if memory is not None:
            try:
                await memory.writeback(context)
            except Exception:
                if getattr(bundle.agent.memory, "on_error", "fail") == "fail":
                    raise

        context.state["deepsearch_summary"] = str(final_output or "").strip()

        # Persist ResearchState
        self._sessions.save_state(session_id, dict(context.state))

        self._sessions.save(
            session_id,
            messages=context.transcript,
            artifacts=[*list(context.session_artifacts), *list(context.artifacts)],
        )

        result = RunResult(
            run_id=request.run_id,
            final_output=str(final_output or ""),
            stop_reason=StopReason.COMPLETED,
            usage=usage,
            artifacts=list(context.artifacts),
            metadata={"agent_id": agent_id, "session_id": session_id},
        )

        if context_assembler is not None:
            finalized = await context_assembler.finalize(
                request=request,
                session_state=session_state,
                session_manager=self._sessions,
                result=result,
            )
            if finalized is not None:
                result = finalized

        return result

    async def run(
        self,
        *,
        agent_id: str,
        session_id: str,
        input_text: str,
        budget: RunBudget | None = None,
    ) -> str:
        result = await self.run_detailed(
            agent_id=agent_id,
            session_id=session_id,
            input_text=input_text,
            budget=budget,
        )
        if result.stop_reason == StopReason.FAILED:
            msg = result.error_details.message if result.error_details else "Run failed"
            raise RuntimeError(msg)
        return str(result.final_output or "")

    async def run_detailed(
        self,
        *,
        agent_id: str,
        session_id: str,
        input_text: str,
        budget: RunBudget | None = None,
    ) -> RunResult[str]:
        urls = _extract_urls(input_text)

        if urls:
            # Link mode: use lightweight link_summarizer agent
            return await self._run_single(
                agent_id="link_summarizer",
                session_id=session_id,
                input_text=input_text,
            )

        # Research mode: planner -> researcher
        # Check for incremental research: if session has existing state with findings
        saved_state = self._sessions.load_state(session_id)
        existing_rs = None
        if saved_state and "research_state" in saved_state:
            try:
                existing_rs = ResearchState.from_dict(saved_state["research_state"])
            except Exception:
                pass

        if existing_rs is not None and existing_rs.plan is not None:
            # Check if new question overlaps with existing plan
            overlap = self._check_incremental_overlap(input_text, existing_rs)
            if overlap == "sufficient":
                # Return cached findings directly
                return await self._run_single(
                    agent_id="researcher",
                    session_id=session_id,
                    input_text=(
                        f"[Context] This is a follow-up question in the same research session.\n"
                        f"[Previous Question] {existing_rs.plan.core_question}\n"
                        f"[Previous Findings]\n"
                        + "\n".join(
                            f"- {item.question}: {item.findings[:200]}"
                            for item in existing_rs.plan.items
                            if item.findings
                        )
                        + f"\n\n[Follow-up Question]\n{input_text}\n\n"
                        "Answer the follow-up based on the previous findings. "
                        "If the previous findings are insufficient, note what additional research is needed."
                    ),
                )

        # Step 1: Generate structured research plan with planner
        plan_result = await self._run_single(
            agent_id="planner",
            session_id=f"{session_id}_plan",
            input_text=input_text,
            system_prompt_fragments=[_PLANNER_PROMPT],
        )

        if plan_result.stop_reason == StopReason.FAILED:
            return plan_result

        # Parse structured plan from planner output
        plan_text = str(plan_result.final_output or "").strip()
        research_plan = self._parse_plan(plan_text)

        # If incremental, merge with existing plan (skip done items)
        if existing_rs is not None and existing_rs.plan is not None:
            research_plan = self._merge_plans(existing_rs.plan, research_plan)

        # Save plan into ResearchState for this session
        if existing_rs is not None:
            existing_rs.plan = research_plan
            # Ensure state is seeded with existing RS
            state_for_researcher = existing_rs.to_dict()
        else:
            state_for_researcher = {"research_state": ResearchState(plan=research_plan).to_dict()}

        # Step 2: Execute plan with researcher
        plan_items_text = self._format_plan_for_researcher(research_plan)
        combined_input = (
            f"[Research Plan]\n{plan_items_text}\n\n"
            f"[Original Question]\n{input_text}\n\n"
            "Follow the Research Plan above. Execute each step systematically. "
            "Mark each item as done when you have sufficient sources and findings. "
            "You may combine items or adjust order if it makes sense."
        )

        return await self._run_single(
            agent_id="researcher",
            session_id=session_id,
            input_text=combined_input,
            initial_state=state_for_researcher,
        )

    def _parse_plan(self, plan_text: str) -> ResearchPlan:
        """Parse planner output into ResearchPlan.

        Tries JSON first, falls back to extracting from markdown if needed.
        """
        import json

        # Try to extract JSON from the text
        plan_text = plan_text.strip()
        # Remove markdown code fences if present
        if plan_text.startswith("```"):
            lines = plan_text.splitlines()
            # Find first and last ```
            start = 0
            end = len(lines)
            for i, line in enumerate(lines):
                if line.strip().startswith("```"):
                    if start == 0 and i == 0:
                        start = i + 1
                    else:
                        end = i
                        break
            plan_text = "\n".join(lines[start:end]).strip()

        try:
            data = json.loads(plan_text)
            return ResearchPlan.from_dict(data)
        except json.JSONDecodeError:
            # Fallback: create a simple plan from the text
            return ResearchPlan(
                core_question="Research task",
                items=[],
                expected_output=plan_text[:500],
            )

    def _check_incremental_overlap(
        self, input_text: str, existing_rs: ResearchState
    ) -> str:
        """Check if new input overlaps with existing research.

        Returns: 'sufficient' | 'partial' | 'none'
        """
        if not existing_rs.plan or not existing_rs.plan.items:
            return "none"

        # If all items are done and we have sources, it's sufficient
        done_ratio = existing_rs.plan.progress
        if done_ratio >= 0.8 and len(existing_rs.sources) >= 1:
            # Simple keyword overlap check
            new_words = set(self._normalize_for_overlap(input_text).split())
            existing_words = set()
            existing_words.update(self._normalize_for_overlap(existing_rs.plan.core_question).split())
            for item in existing_rs.plan.items:
                existing_words.update(self._normalize_for_overlap(item.question).split())
            if new_words & existing_words:
                return "sufficient"

        return "none"

    @staticmethod
    def _normalize_for_overlap(text: str) -> str:
        """Normalize text for keyword overlap comparison."""
        text = text.lower()
        import re
        text = re.sub(r"[^\w\s]", " ", text)
        # Remove common stopwords
        stopwords = {
            "a", "an", "the", "is", "are", "was", "were", "be", "been",
            "have", "has", "had", "do", "does", "did", "will", "would",
            "could", "should", "may", "might", "can", "to", "of", "in",
            "for", "on", "with", "at", "by", "from", "as", "and", "or",
            "what", "how", "why", "when", "where", "who", "which",
        }
        words = [w for w in text.split() if w and w not in stopwords and len(w) > 2]
        return " ".join(words)

    def _merge_plans(
        self, existing_plan: ResearchPlan, new_plan: ResearchPlan
    ) -> ResearchPlan:
        """Merge plans: keep all items from existing, add new items from new_plan."""
        existing_questions = {i.question for i in existing_plan.items}
        merged_items = list(existing_plan.items)

        for item in new_plan.items:
            if item.question not in existing_questions:
                merged_items.append(item)

        return ResearchPlan(
            core_question=new_plan.core_question or existing_plan.core_question,
            items=merged_items,
            expected_output=new_plan.expected_output or existing_plan.expected_output,
        )

    def _format_plan_for_researcher(self, plan: ResearchPlan) -> str:
        """Format a ResearchPlan as text for the researcher input."""
        lines: list[str] = []
        lines.append(f"Core Question: {plan.core_question}")
        lines.append("")
        if plan.items:
            lines.append("Items to investigate:")
            for i, item in enumerate(plan.items, 1):
                lines.append(f"{i}. {item.question}")
                if item.search_queries:
                    lines.append(f"   Search: {', '.join(item.search_queries)}")
                if item.source_types:
                    lines.append(f"   Sources needed: {', '.join(item.source_types)}")
                lines.append(f"   Status: {item.status}")
                lines.append("")
        if plan.expected_output:
            lines.append(f"Expected Output: {plan.expected_output}")
        return "\n".join(lines)

    async def close(self) -> None:
        for bundle in self._bundles.values():
            memory = getattr(bundle.plugins, "memory", None)
            if memory is not None and hasattr(memory, "close"):
                await memory.close()
        await self._event_bus.close()
