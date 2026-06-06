"""DeepSearchPattern — native-tool-calling ReAct loop for research.

Based on CoreCoderPattern but adapted for deep research:
- Research-oriented system prompt (search, read, synthesize)
- Same robust tool-calling loop with Anthropic/OpenAI native shapes
- Error recovery by feeding exceptions back as tool_result blocks
"""

from __future__ import annotations

import json
import time
from typing import Any
from uuid import uuid4

from openagents.errors.exceptions import ModelRetryError, ToolError
from openagents.interfaces.diagnostics import LLMCallMetrics
from openagents.interfaces.pattern import PatternPlugin, unwrap_tool_result
from openagents.interfaces.runtime import ErrorDetails

from .prompts import RESEARCH_PRINCIPLES, build_runtime_fragment, gather_runtime_context
from .citation_verifier import CitationVerifier
from .context_manager import ContextManager
from .contradiction_detector import ContradictionDetector
from .fetcher import ContentFetcher
from .state import ResearchState

_DEFAULT_MAX_STEPS = 20
_DEFAULT_MAX_TOKENS = 4096
_TOOL_RESULT_CHAR_LIMIT = 5_000
_DEFAULT_COVERAGE_INTERVAL = 5

_COVERAGE_CHECK_PROMPT = (
    "Coverage check: Review the research so far. "
    "List 1-3 specific angles, viewpoints, or recent developments that may still be missing. "
    "If significant gaps remain, call a search tool to fill them. "
    "If coverage is adequate, continue synthesizing."
)


class DeepSearchPattern(PatternPlugin):
    """Native tool-calling ReAct loop for research tasks."""

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config=config or {})
        self._max_steps = int(self.config.get("max_steps", _DEFAULT_MAX_STEPS))
        self._max_tokens = int(self.config.get("max_tokens", _DEFAULT_MAX_TOKENS))
        self._temperature = self.config.get("temperature")
        self._model_override = self.config.get("model")

    def compose_system_prompt(self, base_prompt: str, *, step: int = 0, max_steps: int = 0) -> str:
        """Inject research principles + plan status + dynamic runtime fragment + step counter."""
        ctx = self.context
        fragments: list[str] = []
        base = (base_prompt or "").strip()
        if base:
            fragments.append(base)
        fragments.append(RESEARCH_PRINCIPLES.strip())

        # Inject plan progress if available
        if ctx is not None:
            state_data = ctx.state.get("research_state", {})
            if state_data and "plan" in state_data:
                from .plan import ResearchPlan
                try:
                    plan = ResearchPlan.from_dict(state_data["plan"])
                    if plan.items:
                        plan_lines = ["# Plan Progress"]
                        for item in plan.items:
                            icon = "✓" if item.status == "done" else "○"
                            plan_lines.append(f"{icon} {item.question}")
                            if item.findings:
                                plan_lines.append(f"   Findings: {item.findings[:100]}")
                        fragments.append("\n".join(plan_lines))
                except Exception:
                    pass

        if ctx is not None:
            runtime_kwargs = gather_runtime_context(ctx)
            runtime_fragment = build_runtime_fragment(**runtime_kwargs)
            if runtime_fragment.strip():
                fragments.append(runtime_fragment.strip())
            fragments.extend(
                fragment.strip()
                for fragment in ctx.system_prompt_fragments
                if isinstance(fragment, str) and fragment.strip()
            )
        if step > 0 and max_steps > 0:
            fragments.append(f"当前第 {step} 步 / 共 {max_steps} 步。还剩 {max_steps - step} 步。"
                             f"如果剩余步数 <= 3，请立即开始写最终报告，不要再调用工具。")
        return "\n\n".join(f for f in fragments if f)

    async def execute(self) -> str:
        """Run the ReAct loop until the model emits a text-only turn."""
        ctx = self.context
        if ctx is None:
            raise RuntimeError("DeepSearchPattern.execute requires setup() first")
        if ctx.llm_client is None:
            raise RuntimeError("DeepSearchPattern needs an llm_client")

        # Restore ResearchState from ctx.state
        state_data = ctx.state.get("research_state", {})
        research_state = ResearchState.from_dict(state_data) if state_data else ResearchState()

        tool_schemas = self._build_tool_schemas()

        messages: list[dict[str, Any]] = []
        for entry in ctx.transcript:
            normalized = _normalize_history_message(entry)
            if normalized is not None:
                messages.append(normalized)

        if not _last_message_is_user(messages):
            messages.append({"role": "user", "content": ctx.input_text})

        final_text = ""
        consecutive_empty = 0
        max_consecutive_empty = 2
        coverage_interval = int(
            self.config.get("coverage_check_interval", _DEFAULT_COVERAGE_INTERVAL)
        )

        for step in range(1, self._max_steps + 1):
            # Check if plan is fully completed — if so, force synthesis
            state_data = ctx.state.get("research_state", {})
            if state_data and "plan" in state_data:
                from .plan import ResearchPlan
                try:
                    plan = ResearchPlan.from_dict(state_data["plan"])
                    if plan.items and all(i.status == "done" for i in plan.items):
                        # Inject a nudge to start synthesizing
                        messages.append({
                            "role": "user",
                            "content": (
                                "All plan items are complete. "
                                "Please synthesize the findings into the final report now."
                            ),
                        })
                except Exception:
                    pass

            system_prompt = self.compose_system_prompt("", step=step, max_steps=self._max_steps)

            # Smart coverage check: decide whether to prompt for gaps or nudge synthesis
            should_coverage = False
            should_synthesize = False
            if step > 1 and self._has_search_history(messages):
                state_data = ctx.state.get("research_state", {})
                check = self._smart_coverage_check(state_data, step)
                if check == "synthesize":
                    should_synthesize = True
                elif check == "coverage":
                    should_coverage = True

            if should_synthesize:
                messages.append({
                    "role": "user",
                    "content": (
                        "Coverage is sufficient or information is saturated. "
                        "Please synthesize the final report now."
                    ),
                })
                await self.emit("pattern.synthesize_nudge", step=step)
            elif should_coverage:
                messages.append({
                    "role": "user",
                    "content": _COVERAGE_CHECK_PROMPT,
                })
                await self.emit(
                    "pattern.coverage_check",
                    step=step,
                    interval=coverage_interval,
                )

            response = await self._invoke_llm(
                messages=[{"role": "system", "content": system_prompt}, *messages],
                tools=tool_schemas,
            )

            assistant_content = response.content or _wrap_text(response.output_text)
            tool_calls = response.tool_calls or []
            # Ensure every tool_call has a stable call_id before we build any messages.
            for call in tool_calls:
                if not getattr(call, "id", None):
                    call.id = f"call_{uuid4().hex[:12]}"
            text_part = response.output_text or ""

            if not tool_calls:
                stripped = text_part.strip()
                if stripped:
                    final_text = stripped
                    messages.append(self._assistant_text_message(stripped, assistant_content))
                    await self.emit(
                        "pattern.completed",
                        steps=step,
                        final_chars=len(final_text),
                    )
                    break
                consecutive_empty += 1
                await self.emit(
                    "pattern.empty_response",
                    step=step,
                    consecutive=consecutive_empty,
                )
                if consecutive_empty >= max_consecutive_empty:
                    final_text = (
                        f"[DeepSearch] model returned {consecutive_empty} consecutive empty responses; "
                        "stopping without a final answer."
                    )
                    await self.emit(
                        "pattern.empty_response_budget_exhausted",
                        steps=step,
                    )
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous response was empty. If you have completed the research, "
                            "respond with a text summary. Otherwise, continue by calling a tool."
                        ),
                    }
                )
                continue

            consecutive_empty = 0

            # In the last 3 steps, intercept tool calls and return a soft error
            # so the model is forced to produce text instead.
            force_text = step > self._max_steps - 3
            if force_text and tool_calls:
                nudge_msg = (
                    f"[Step {step}/{self._max_steps}] 步数已用尽。"
                    "请立即根据已有信息撰写最终研究报告，不要再调用任何工具。"
                )
                if self._uses_openai_conversation():
                    messages.append(self._assistant_tool_call_message(tool_calls, text_part))
                    blocked: list[dict[str, Any]] = []
                    for call in tool_calls:
                        call_id = call.id or f"call_{__import__('uuid').uuid4().hex[:12]}"
                        blocked.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": call.name,
                            "content": nudge_msg,
                        })
                    messages.extend(blocked)
                else:
                    messages.append({"role": "assistant", "content": assistant_content})
                    blocks: list[dict[str, Any]] = []
                    for call in tool_calls:
                        call_id = call.id or f"call_{__import__('uuid').uuid4().hex[:12]}"
                        blocks.append(
                            _tool_result_block(call_id, nudge_msg, is_error=True)
                        )
                    messages.append({"role": "user", "content": blocks})
            else:
                if self._uses_openai_conversation():
                    messages.append(self._assistant_tool_call_message(tool_calls, text_part))
                    tool_result_messages = await self._dispatch_tool_calls(
                        tool_calls,
                        as_openai_messages=True,
                    )
                    messages.extend(tool_result_messages)
                else:
                    messages.append({"role": "assistant", "content": assistant_content})
                    tool_result_blocks = await self._dispatch_tool_calls(tool_calls)
                    messages.append({"role": "user", "content": tool_result_blocks})

            # Archive conversation history periodically
            state_data = ctx.state.get("research_state", {})
            research_state = ResearchState.from_dict(state_data) if state_data else ResearchState()
            ctx_mgr = ContextManager(research_state)
            await ctx_mgr.archive_if_needed(messages, step, ctx.llm_client)
            ctx.state["research_state"] = research_state.to_dict()
        else:
            await self.emit(
                "pattern.step_budget_exhausted",
                max_steps=self._max_steps,
            )
            final_text = (
                final_text
                or "[DeepSearch] step budget exhausted before producing a final answer."
            )

        # Citation verification
        state_data = ctx.state.get("research_state", {})
        research_state = ResearchState.from_dict(state_data) if state_data else ResearchState()
        if research_state.sources and final_text:
            verifier = CitationVerifier(research_state)
            report = verifier.verify(final_text)
            if report.unverified > 0:
                final_text += report.to_text()

            # Contradiction detection
            detector = ContradictionDetector(research_state)
            cd_report = detector.detect()
            if cd_report.contradictions:
                final_text += cd_report.to_text()

        ctx.transcript[:] = [
            dict(entry)
            for entry in messages
            if entry.get("role") in ("user", "assistant", "tool")
        ]
        return final_text

    def _build_tool_schemas(self) -> list[dict[str, Any]]:
        """Render tool definitions in provider-native shape."""
        ctx = self.context
        provider = getattr(getattr(ctx, "llm_client", None), "provider_name", "")
        use_openai_shape = provider.startswith("openai_compatible") or provider.startswith(
            "litellm"
        )
        schemas: list[dict[str, Any]] = []
        for tool_id, bound in (ctx.tools or {}).items():
            raw = getattr(bound, "_tool", bound)
            description = getattr(raw, "description", "") or ""
            schema_fn = getattr(raw, "schema", None)
            if callable(schema_fn):
                input_schema = schema_fn() or {"type": "object", "properties": {}}
            else:
                input_schema = {"type": "object", "properties": {}}
            if use_openai_shape:
                schemas.append(
                    {
                        "type": "function",
                        "function": {
                            "name": tool_id,
                            "description": description,
                            "parameters": input_schema,
                        },
                    }
                )
            else:
                schemas.append(
                    {
                        "name": tool_id,
                        "description": description,
                        "input_schema": input_schema,
                    }
                )
        return schemas

    async def _dispatch_tool_calls(
        self,
        tool_calls: list[Any],
        *,
        as_openai_messages: bool = False,
    ) -> list[dict[str, Any]]:
        """Run each tool call and build provider-native result messages."""
        ctx = self.context
        result_payloads: list[dict[str, Any]] = []

        # Restore ResearchState
        state_data = ctx.state.get("research_state", {})
        research_state = ResearchState.from_dict(state_data) if state_data else ResearchState()

        for call in tool_calls:
            tool_id = call.name
            params = call.arguments if isinstance(call.arguments, dict) else {}
            call_id = call.id or f"call_{uuid4().hex[:12]}"
            await self.emit("tool.called", tool_id=tool_id, params=params)

            # --- ResearchState deduplication ---
            # 1. Search dedup: if ddg search with same query already done, skip
            if tool_id == "ddg" and params.get("action") == "search":
                query = str(params.get("query", "")).strip()
                if query and not research_state.should_search(query):
                    msg = f"[ResearchState] Query already searched: '{query}'. Skipping duplicate."
                    await self.emit("tool.skipped", tool_id=tool_id, reason="duplicate_search", query=query)
                    result_payloads.append(
                        self._tool_result_message(
                            tool_call_id=call_id,
                            tool_name=tool_id,
                            content=msg,
                            is_error=False,
                            as_openai_message=as_openai_messages,
                        )
                    )
                    continue
                if query:
                    research_state.record_search(query)

            # 2. Fetch dedup: if URL already permanently failed or has digest, skip
            if tool_id in ("ddg", "http") and (params.get("action") == "fetch_content" or tool_id == "http"):
                url = str(params.get("url", "")).strip()
                if url:
                    if not research_state.should_fetch(url):
                        err = research_state.get_failed_error(url)
                        if err:
                            msg = f"[ResearchState] Previously failed: {err}"
                        else:
                            digest = research_state.get_source(url)
                            if digest:
                                msg = f"[ResearchState] Already fetched.\n{digest.to_context()}"
                            else:
                                msg = f"[ResearchState] URL already processed."
                        await self.emit("tool.skipped", tool_id=tool_id, reason="duplicate_fetch", url=url)
                        result_payloads.append(
                            self._tool_result_message(
                                tool_call_id=call_id,
                                tool_name=tool_id,
                                content=msg,
                                is_error=bool(err),
                                as_openai_message=as_openai_messages,
                            )
                        )
                        continue

            if tool_id not in (ctx.tools or {}):
                err_msg = f"Tool '{tool_id}' is not registered."
                await self.emit("tool.failed", tool_id=tool_id, error=err_msg)
                result_payloads.append(
                    self._tool_result_message(
                        tool_call_id=call_id,
                        tool_name=tool_id,
                        content=err_msg,
                        is_error=True,
                        as_openai_message=as_openai_messages,
                    )
                )
                continue

            # --- ContentFetcher routing for URL retrieval ---
            is_fetch_call = (
                tool_id in ("ddg", "http")
                and (params.get("action") == "fetch_content" or tool_id == "http")
            )

            if is_fetch_call:
                url = str(params.get("url", "")).strip()
                fetcher = ContentFetcher(ctx.tools, research_state, ctx.llm_client)
                result = await fetcher.fetch(url)
                # Persist state after fetch
                ctx.state["research_state"] = research_state.to_dict()
                if result.success:
                    payload = result.content
                    if result.digest:
                        ctx.tool_results.append({"tool_id": tool_id, "result": result.digest.to_dict()})
                    await self.emit("tool.succeeded", tool_id=tool_id, result=result.digest.to_dict() if result.digest else {})
                    result_payloads.append(
                        self._tool_result_message(
                            tool_call_id=call_id,
                            tool_name=tool_id,
                            content=payload,
                            is_error=False,
                            as_openai_message=as_openai_messages,
                        )
                    )
                else:
                    err_msg = result.error or "Fetch failed"
                    await self.emit("tool.failed", tool_id=tool_id, error=err_msg)
                    result_payloads.append(
                        self._tool_result_message(
                            tool_call_id=call_id,
                            tool_name=tool_id,
                            content=err_msg,
                            is_error=True,
                            as_openai_message=as_openai_messages,
                        )
                    )
                continue

            tool = ctx.tools[tool_id]
            before_calls = ctx.usage.tool_calls if ctx.usage is not None else None
            try:
                raw_result = await tool.invoke(params, ctx)
            except ModelRetryError as retry_exc:
                await self.emit(
                    "tool.retry_requested",
                    tool_id=tool_id,
                    error=str(retry_exc),
                )
                result_payloads.append(
                    self._tool_result_message(
                        tool_call_id=call_id,
                        tool_name=tool_id,
                        content=str(retry_exc),
                        is_error=True,
                        as_openai_message=as_openai_messages,
                    )
                )
                continue
            except ToolError as tool_exc:
                err_text = str(tool_exc)
                await self.emit(
                    "tool.failed",
                    tool_id=tool_id,
                    error=err_text,
                    error_details=ErrorDetails.from_exception(tool_exc).model_dump(),
                )
                result_payloads.append(
                    self._tool_result_message(
                        tool_call_id=call_id,
                        tool_name=tool_id,
                        content=f"Tool error: {tool_exc}",
                        is_error=True,
                        as_openai_message=as_openai_messages,
                    )
                )
                # Record failed fetch
                if tool_id in ("ddg", "http") and (params.get("action") == "fetch_content" or tool_id == "http"):
                    url = str(params.get("url", "")).strip()
                    if url:
                        research_state.record_fetch_attempt(url, tool_id, False, err_text)
                continue
            except Exception as exc:
                err_text = str(exc)
                await self.emit(
                    "tool.failed",
                    tool_id=tool_id,
                    error=err_text,
                    error_details=ErrorDetails.from_exception(exc).model_dump(),
                )
                result_payloads.append(
                    self._tool_result_message(
                        tool_call_id=call_id,
                        tool_name=tool_id,
                        content=f"Unexpected tool failure: {exc}",
                        is_error=True,
                        as_openai_message=as_openai_messages,
                    )
                )
                # Record failed fetch
                if tool_id in ("ddg", "http") and (params.get("action") == "fetch_content" or tool_id == "http"):
                    url = str(params.get("url", "")).strip()
                    if url:
                        research_state.record_fetch_attempt(url, tool_id, False, err_text)
                continue

            data, executor_meta = unwrap_tool_result(raw_result)
            ctx.tool_results.append({"tool_id": tool_id, "result": data})
            if (
                ctx.usage is not None
                and before_calls is not None
                and ctx.usage.tool_calls == before_calls
            ):
                ctx.usage.tool_calls += 1
            await self.emit(
                "tool.succeeded",
                tool_id=tool_id,
                result=data,
                executor_metadata=executor_meta,
            )

            payload = _format_tool_result(data)
            result_payloads.append(
                self._tool_result_message(
                    tool_call_id=call_id,
                    tool_name=tool_id,
                    content=payload,
                    is_error=False,
                    as_openai_message=as_openai_messages,
                )
            )

            # Record successful fetch in ResearchState
            if tool_id in ("ddg", "http") and (params.get("action") == "fetch_content" or tool_id == "http"):
                url = str(params.get("url", "")).strip()
                if url:
                    research_state.record_fetch_attempt(url, tool_id, True, None)

        # Persist ResearchState back to ctx.state
        ctx.state["research_state"] = research_state.to_dict()
        return result_payloads

    def _truncate_messages(self, messages: list[dict[str, Any]], max_chars: int = 24_000) -> list[dict[str, Any]]:
        """Hard-cap total message length before sending to LLM.

        Keeps system prompt + most recent complete conversation turns.
        Never splits a tool_call / tool_result pair.
        """
        total = sum(len(str(m.get("content", ""))) for m in messages)
        if total <= max_chars:
            return messages

        # Separate system messages
        system_msgs = [m for m in messages if m.get("role") == "system"]
        rest = [m for m in messages if m.get("role") != "system"]

        # Group rest into conversation turns.
        # A turn is: [assistant (optional tool_calls)] + [user/tool results]
        # We build from the end backward.
        turns: list[list[dict[str, Any]]] = []
        i = len(rest) - 1
        while i >= 0:
            # Collect user/tool messages at the end of a turn
            turn_tail: list[dict[str, Any]] = []
            while i >= 0 and rest[i].get("role") in ("user", "tool"):
                turn_tail.append(rest[i])
                i -= 1
            # Collect the assistant message before this user/tool block
            turn_head: list[dict[str, Any]] = []
            while i >= 0 and rest[i].get("role") == "assistant":
                turn_head.append(rest[i])
                i -= 1
            turn = turn_head + list(reversed(turn_tail))
            turns.append(turn)

        kept = list(system_msgs)
        for turn in reversed(turns):
            turn_chars = sum(len(str(m.get("content", ""))) for m in turn)
            kept_chars = sum(len(str(m.get("content", ""))) for m in kept)
            if kept_chars + turn_chars > max_chars:
                break
            kept.extend(turn)

        return kept

    async def _invoke_llm(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> Any:
        """Call ctx.llm_client.generate() with usage tracking + events."""
        ctx = self.context
        model = self._model_override
        await self.emit("llm.called", model=model)
        started = time.monotonic()

        # Apply context management: inject state data and enforce budget
        state_data = ctx.state.get("research_state", {})
        research_state = ResearchState.from_dict(state_data) if state_data else ResearchState()
        ctx_mgr = ContextManager(research_state)
        messages = ctx_mgr.prepare_messages(messages)

        messages = self._truncate_messages(messages)

        try:
            response = await ctx.llm_client.generate(
                messages=messages,
                model=model,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                tools=tools,
            )
        except BaseException as exc:
            latency_ms = (time.monotonic() - started) * 1000.0
            metrics = LLMCallMetrics(
                model=model or "",
                latency_ms=latency_ms,
                input_tokens=0,
                output_tokens=0,
                cached_tokens=0,
                error=str(exc),
            )
            await self.emit(
                "llm.failed",
                model=model,
                error=str(exc),
                _metrics=metrics,
                error_details=ErrorDetails.from_exception(exc).model_dump(),
            )
            raise
        latency_ms = (time.monotonic() - started) * 1000.0

        cached_read = 0
        if ctx.usage is not None:
            ctx.usage.llm_calls += 1
            if response.usage is not None:
                ctx.usage.input_tokens += response.usage.input_tokens
                ctx.usage.output_tokens += response.usage.output_tokens
                ctx.usage.total_tokens += response.usage.total_tokens
                meta = response.usage.metadata or {}
                cached_read = int(
                    meta.get("cache_read_input_tokens", meta.get("cached_tokens", 0)) or 0
                )
                cache_creation = int(meta.get("cache_creation_input_tokens", 0) or 0)
                ctx.usage.input_tokens_cached += cached_read
                ctx.usage.input_tokens_cache_creation += cache_creation
                call_cost = meta.get("cost_usd")
                if call_cost is None:
                    ctx.scratch["__cost_unavailable__"] = True
                    ctx.usage.cost_usd = None
                else:
                    current = ctx.usage.cost_usd if ctx.usage.cost_usd is not None else 0.0
                    ctx.usage.cost_usd = current + float(call_cost)
                    for bucket, amount in (meta.get("cost_breakdown") or {}).items():
                        ctx.usage.cost_breakdown[bucket] = (
                            ctx.usage.cost_breakdown.get(bucket, 0.0) + float(amount)
                        )

        metrics = LLMCallMetrics(
            model=model or "",
            latency_ms=latency_ms,
            input_tokens=response.usage.input_tokens if response.usage else 0,
            output_tokens=response.usage.output_tokens if response.usage else 0,
            cached_tokens=cached_read,
        )
        await self.emit(
            "usage.updated",
            usage=ctx.usage.model_dump() if ctx.usage else None,
        )
        await self.emit("llm.succeeded", model=model, _metrics=metrics)
        return response

    def _smart_coverage_check(self, state_data: dict[str, Any], current_step: int) -> str:
        """Decide whether to do coverage check, synthesize, or nothing.

        Returns: 'coverage' | 'synthesize' | 'skip'
        """
        from .state import ResearchState

        try:
            state = ResearchState.from_dict(state_data) if state_data else ResearchState()
        except Exception:
            return "skip"

        # 1. Plan completion: all items done -> synthesize
        if state.plan is not None and state.plan.items:
            if all(i.status == "done" for i in state.plan.items):
                return "synthesize"

        # 2. Source sufficiency: enough high-quality sources -> synthesize
        high_quality = [s for s in state.sources if s.credibility >= 0.7]
        if len(high_quality) >= 3:
            return "synthesize"

        # 3. Information saturation: recent searches brought no new sources
        recent_sources = state.sources[-5:] if len(state.sources) >= 5 else state.sources
        if len(state.queries) >= 3 and len(recent_sources) == 0:
            return "synthesize"

        # 4. Step-based fallback: every N steps do coverage check
        coverage_interval = int(self.config.get("coverage_check_interval", _DEFAULT_COVERAGE_INTERVAL))
        if coverage_interval > 0 and current_step > 1 and current_step % coverage_interval == 0:
            return "coverage"

        return "skip"

    def _has_search_history(self, messages: list[dict[str, Any]]) -> bool:
        """Return True if messages contain search tool results."""
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                # Check for search-related keywords in tool results
                if any(kw in content.lower() for kw in ("search", "query", "results", "unified_search", "tavily")):
                    return True
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        text = block.get("text", "")
                        if isinstance(text, str) and any(
                            kw in text.lower()
                            for kw in ("search", "query", "results", "unified_search", "tavily")
                        ):
                            return True
        return False

    def _provider_name(self) -> str:
        ctx = self.context
        return str(getattr(getattr(ctx, "llm_client", None), "provider_name", "") or "")

    def _uses_openai_conversation(self) -> bool:
        return self._provider_name() != "anthropic"

    def _assistant_text_message(
        self,
        text: str,
        assistant_content: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if self._uses_openai_conversation():
            return {"role": "assistant", "content": text}
        if assistant_content:
            return {"role": "assistant", "content": assistant_content}
        return {"role": "assistant", "content": text}

    def _assistant_tool_call_message(
        self,
        tool_calls: list[Any],
        text_part: str,
    ) -> dict[str, Any]:
        payload_calls: list[dict[str, Any]] = []
        for call in tool_calls:
            arguments = call.arguments if isinstance(call.arguments, dict) else {}
            payload_calls.append(
                {
                    "id": call.id or f"call_{uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
            )
        return {
            "role": "assistant",
            "content": text_part or None,
            "tool_calls": payload_calls,
        }

    def _tool_result_message(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        content: str,
        is_error: bool,
        as_openai_message: bool,
    ) -> dict[str, Any]:
        if as_openai_message:
            return {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": tool_name,
                "content": content,
            }
        return _tool_result_block(tool_call_id, content, is_error=is_error)


def _wrap_text(text: str) -> list[dict[str, Any]]:
    if not text:
        return []
    return [{"type": "text", "text": text}]


def _normalize_history_message(entry: dict[str, Any]) -> dict[str, Any] | None:
    role = entry.get("role")
    if role not in ("user", "assistant", "system", "tool"):
        return None
    normalized: dict[str, Any] = {"role": role}
    if "content" in entry:
        normalized["content"] = entry.get("content")
    if role == "assistant" and "tool_calls" in entry:
        normalized["tool_calls"] = entry.get("tool_calls")
    if role == "tool":
        if "tool_call_id" in entry:
            normalized["tool_call_id"] = entry.get("tool_call_id")
        if "name" in entry:
            normalized["name"] = entry.get("name")
    return normalized


def _last_message_is_user(messages: list[dict[str, Any]]) -> bool:
    for entry in reversed(messages):
        role = entry.get("role")
        if role in ("user", "assistant"):
            return role == "user"
    return False


def _tool_result_block(
    tool_use_id: str, content: str, *, is_error: bool
) -> dict[str, Any]:
    block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": content,
    }
    if is_error:
        block["is_error"] = True
    return block


def _format_tool_result(data: Any) -> str:
    """Render tool result into string for tool_result block."""
    if isinstance(data, dict):
        message = data.get("message")
        if isinstance(message, str) and message.strip():
            return _truncate(message)
        try:
            return _truncate(json.dumps(data, ensure_ascii=False, default=str))
        except (TypeError, ValueError):
            return _truncate(str(data))
    if isinstance(data, str):
        return _truncate(data)
    return _truncate(str(data))


class LinkModePattern(DeepSearchPattern):
    """Simplified pattern for link summarization.

    Flow: opencli download → read_file → analyze → delete_file → output.
    No search, no coverage check, no step-forcing at the end.
    """

    _LINK_SYSTEM_PROMPT = """\
You are a link analysis agent. Your job is to read the content at the provided URL and produce a structured summary.

Workflow:
1. Use `opencli` to download the page as markdown.
   - Example: opencli(site="weixin", command="download", args=["--url", "<URL>", "--format", "md"])
   - Infer the site from the URL domain.
2. Use `read_file` to read the downloaded .md file.
3. Analyze and summarize the content. Output your summary immediately after reading.
4. (Optional) Use `delete_file` with a `path` parameter to clean up. If you don't know the exact path, skip this step.

Output format:
## Summary
[One-paragraph overview]

## Key Findings
- [Finding with citation]

## Cross-Source Analysis
[If multiple sources, compare them]

## Notable Quotes
> "..." — [Source](url)

Rules:
- ALWAYS try opencli first for any link.
- If opencli fails, note the failure and summarize what you can.
- Do NOT call search tools — this is link mode, not research mode.
- After reading the file, immediately output your analysis. Do NOT keep retrying delete_file if it fails.
- Be concise. The user wants a summary, not a full report.
"""

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config=config or {})
        self._max_steps = int(self.config.get("max_steps", 5))

    def compose_system_prompt(self, base_prompt: str, *, step: int = 0, max_steps: int = 0) -> str:
        fragments: list[str] = [self._LINK_SYSTEM_PROMPT]
        base = (base_prompt or "").strip()
        if base:
            fragments.insert(0, base)
        ctx = self.context
        if ctx is not None:
            fragments.extend(
                fragment.strip()
                for fragment in ctx.system_prompt_fragments
                if isinstance(fragment, str) and fragment.strip()
            )
        if step > 0 and max_steps > 0:
            fragments.append(f"Step {step} of {max_steps}.")
        return "\n\n".join(fragments)

    async def execute(self) -> str:
        """Simplified ReAct for link mode — no coverage check, no forced text."""
        ctx = self.context
        if ctx is None:
            raise RuntimeError("LinkModePattern.execute requires setup() first")
        if ctx.llm_client is None:
            raise RuntimeError("LinkModePattern needs an llm_client")

        tool_schemas = self._build_tool_schemas()

        messages: list[dict[str, Any]] = []
        for entry in ctx.transcript:
            normalized = _normalize_history_message(entry)
            if normalized is not None:
                messages.append(normalized)

        if not _last_message_is_user(messages):
            messages.append({"role": "user", "content": ctx.input_text})

        final_text = ""
        for step in range(1, self._max_steps + 1):
            system_prompt = self.compose_system_prompt("", step=step, max_steps=self._max_steps)
            response = await self._invoke_llm(
                messages=[{"role": "system", "content": system_prompt}, *messages],
                tools=tool_schemas,
            )

            assistant_content = response.content or _wrap_text(response.output_text)
            tool_calls = response.tool_calls or []
            text_part = response.output_text or ""

            if not tool_calls:
                stripped = text_part.strip()
                if stripped:
                    final_text = stripped
                    messages.append(self._assistant_text_message(stripped, assistant_content))
                    await self.emit("pattern.completed", steps=step, final_chars=len(final_text))
                    break
                # Empty response — nudge once
                messages.append({
                    "role": "user",
                    "content": "Your response was empty. Please provide the summary.",
                })
                continue

            # Execute tool calls
            if self._uses_openai_conversation():
                messages.append(self._assistant_tool_call_message(tool_calls, text_part))
                tool_result_messages = await self._dispatch_tool_calls(
                    tool_calls, as_openai_messages=True
                )
                messages.extend(tool_result_messages)
            else:
                messages.append({"role": "assistant", "content": assistant_content})
                tool_result_blocks = await self._dispatch_tool_calls(tool_calls)
                messages.append({"role": "user", "content": tool_result_blocks})
        else:
            await self.emit("pattern.step_budget_exhausted", max_steps=self._max_steps)
            final_text = final_text or "[LinkMode] step budget exhausted."

        ctx.transcript[:] = [
            dict(entry) for entry in messages
            if entry.get("role") in ("user", "assistant", "tool")
        ]
        return final_text


def _truncate(text: str) -> str:
    if len(text) <= _TOOL_RESULT_CHAR_LIMIT:
        return text
    head = text[: _TOOL_RESULT_CHAR_LIMIT - 200]
    return head + "\n... (tool output truncated)"
