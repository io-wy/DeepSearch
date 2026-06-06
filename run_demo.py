"""CLI for the DeepSearch agent.

Usage::

    cd DeepSearch
    uv run python run_demo.py --interactive
    uv run python run_demo.py --input "Summarize https://example.com/article"
    uv run python run_demo.py --input "Research: latest trends in AI agents 2025"
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

# Ensure src/ is on PYTHONPATH for local imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from deepsearch.runner import DeepSearchRunner


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def normalize_env_aliases() -> None:
    """Map common env names into LLM_* variables."""
    alias_pairs = (
        ("OPENAI_API_KEY", "LLM_API_KEY"),
        ("OPENAI_BASE_URL", "LLM_API_BASE"),
        ("OPENAI_MODEL", "LLM_MODEL"),
        ("ANTHROPIC_API_KEY", "LLM_API_KEY"),
    )
    for src, dst in alias_pairs:
        if os.environ.get(src) and not os.environ.get(dst):
            os.environ[dst] = os.environ[src]

    provider = os.environ.get("LLM_PROVIDER")
    if not provider:
        api_base = (os.environ.get("LLM_API_BASE") or "").lower()
        if os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_BASE_URL"):
            os.environ["LLM_PROVIDER"] = "openai_compatible"
        elif api_base and "anthropic" not in api_base:
            os.environ["LLM_PROVIDER"] = "openai_compatible"
        else:
            os.environ["LLM_PROVIDER"] = "anthropic"

    if (
        os.environ.get("LLM_PROVIDER") == "openai_compatible"
        and not os.environ.get("LLM_API_BASE")
    ):
        os.environ["LLM_API_BASE"] = "https://api.openai.com/v1"


def _debug_handler(event: Any) -> None:
    """Print runtime events to stderr when --debug is on."""
    name = event.name
    payload = event.payload

    if name == "tool.called":
        tool_id = payload.get("tool_id", "?")
        params = payload.get("params", {})
        print(f"[DEBUG] [tool.called] {tool_id} → {params}", file=sys.stderr)
    elif name == "tool.succeeded":
        tool_id = payload.get("tool_id", "?")
        result = payload.get("result", {})
        result_str = str(result)[:200]
        print(f"[DEBUG] [tool.succeeded] {tool_id} ← {result_str}", file=sys.stderr)
    elif name == "tool.failed":
        tool_id = payload.get("tool_id", "?")
        error = payload.get("error", "?")
        print(f"[DEBUG] [tool.failed] {tool_id} ← {error}", file=sys.stderr)
    elif name == "llm.called":
        model = payload.get("model") or payload.get("_model", "?")
        print(f"[DEBUG] [llm.called] model={model}", file=sys.stderr)
    elif name == "llm.succeeded":
        metrics = payload.get("_metrics")
        if metrics is not None:
            # metrics may be a pydantic model or a dict
            if hasattr(metrics, "input_tokens"):
                inp = getattr(metrics, "input_tokens", "?")
                out = getattr(metrics, "output_tokens", "?")
                cached = getattr(metrics, "cached_tokens", "?")
            else:
                inp = metrics.get("input_tokens", "?")
                out = metrics.get("output_tokens", "?")
                cached = metrics.get("cached_tokens", "?")
            print(
                f"[DEBUG] [llm.succeeded] "
                f"input={inp} output={out} cached={cached}",
                file=sys.stderr,
            )
    elif name == "llm.failed":
        error = payload.get("error", "?")
        print(f"[DEBUG] [llm.failed] {error}", file=sys.stderr)
    elif name == "pattern.completed":
        steps = payload.get("steps", "?")
        final_chars = payload.get("final_chars", "?")
        print(f"[DEBUG] [pattern.completed] steps={steps} final_chars={final_chars}", file=sys.stderr)
    elif name == "pattern.step_budget_exhausted":
        max_steps = payload.get("max_steps", "?")
        print(f"[DEBUG] [pattern.step_budget_exhausted] max_steps={max_steps}", file=sys.stderr)
    elif name.startswith("pattern."):
        print(f"[DEBUG] [{name}] {payload}", file=sys.stderr)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the DeepSearch agent.")
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="start a multi-turn REPL (default when --input is omitted)",
    )
    parser.add_argument(
        "--input",
        help="run one prompt and exit",
    )
    parser.add_argument(
        "--agent-id",
        default="researcher",
        help="agent id from agent.json (default: researcher)",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="reuse an explicit session id (default: auto-generated)",
    )
    parser.add_argument(
        "--debug",
        "-d",
        action="store_true",
        help="print runtime events (tool calls, LLM calls, pattern steps) to stderr",
    )
    return parser.parse_args(argv)


def _print_usage(result: Any) -> None:
    print("=" * 70)
    print("USAGE:")
    print("=" * 70)
    if result.usage is not None:
        print(
            f"  llm_calls={result.usage.llm_calls}  "
            f"tool_calls={result.usage.tool_calls}  "
            f"input={result.usage.input_tokens}  "
            f"output={result.usage.output_tokens}  "
            f"cost_usd={result.usage.cost_usd}"
        )


def _print_final(result: Any) -> None:
    print("=" * 70)
    print("FINAL ANSWER:")
    print("=" * 70)
    if result.stop_reason.value == "failed" and result.error_details is not None:
        print(f"[ERROR] {result.error_details.message}")
    else:
        print(result.final_output)
    print()
    _print_usage(result)


async def _run_one_shot(
    runner: DeepSearchRunner,
    *,
    agent_id: str,
    session_id: str,
    text: str,
) -> None:
    result = await runner.run_detailed(
        agent_id=agent_id,
        session_id=session_id,
        input_text=text,
    )
    _print_final(result)


def _print_repl_help() -> None:
    print("/help                show this help")
    print("/exit or /quit       exit")
    print("/reset               start a fresh session id")
    print("/session             print the current session id")
    print("/usage               print the last turn's usage counters")


async def _run_interactive(
    runner: DeepSearchRunner,
    *,
    agent_id: str,
    session_id: str,
) -> None:
    current_session = session_id
    last_result: Any | None = None
    print(f"[INFO] DeepSearch interactive mode - agent={agent_id} session={current_session}")
    print("[INFO] Type /help for commands.")
    while True:
        try:
            line = input("you> ")
        except EOFError:
            print()
            return
        except KeyboardInterrupt:
            print("\n[INFO] interrupted")
            return

        stripped = line.strip()
        if not stripped:
            continue
        if stripped in {"/exit", "/quit"}:
            return
        if stripped == "/help":
            _print_repl_help()
            continue
        if stripped == "/reset":
            current_session = f"deepsearch-chat-{uuid4().hex[:8]}"
            print(f"[INFO] session reset -> {current_session}")
            continue
        if stripped == "/session":
            print(current_session)
            continue
        if stripped == "/usage":
            if last_result is None:
                print("[INFO] no previous turn")
            else:
                _print_usage(last_result)
            continue

        result = await runner.run_detailed(
            agent_id=agent_id,
            session_id=current_session,
            input_text=stripped,
        )
        last_result = result
        if result.stop_reason.value == "failed" and result.error_details is not None:
            print(f"agent> [ERROR] {result.error_details.message}")
        else:
            print(f"agent> {result.final_output}")


async def main_async(args: argparse.Namespace) -> int:
    root = Path(__file__).parent
    load_env(root / ".env")
    normalize_env_aliases()

    required_key = os.environ.get("LLM_API_KEY_ENV", "LLM_API_KEY")
    if not os.environ.get(required_key) and os.environ.get("LLM_PROVIDER") != "mock":
        print("[ERROR] LLM_API_KEY not set.")
        print(
            "        Copy .env.example to .env and fill in LLM_API_KEY / "
            "LLM_API_BASE / LLM_MODEL, or provide OPENAI_API_KEY / "
            "ANTHROPIC_API_KEY."
        )
        return 1

    runner = DeepSearchRunner(root / "agent.json")

    # Attach debug subscriber when --debug is on
    if args.debug:
        event_bus = runner._event_bus
        event_bus.subscribe("tool.called", _debug_handler)
        event_bus.subscribe("tool.succeeded", _debug_handler)
        event_bus.subscribe("tool.failed", _debug_handler)
        event_bus.subscribe("llm.called", _debug_handler)
        event_bus.subscribe("llm.succeeded", _debug_handler)
        event_bus.subscribe("llm.failed", _debug_handler)
        event_bus.subscribe("pattern.completed", _debug_handler)
        event_bus.subscribe("pattern.step_budget_exhausted", _debug_handler)
        print("[DEBUG] Event subscriber attached — all tool/LLM/pattern events → stderr", file=sys.stderr)

    try:
        if args.input:
            session_id = args.session_id or "deepsearch-once"
            await _run_one_shot(
                runner,
                agent_id=args.agent_id,
                session_id=session_id,
                text=args.input,
            )
        else:
            session_id = args.session_id or f"deepsearch-chat-{uuid4().hex[:8]}"
            await _run_interactive(
                runner,
                agent_id=args.agent_id,
                session_id=session_id,
            )
    finally:
        await runner.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(main_async(parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
