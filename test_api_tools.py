#!/usr/bin/env python3
"""Debug: test API with tools (function calling) like DeepSearch does."""
from __future__ import annotations

import json
import os
import time

import httpx

API_KEY = os.environ.get("LLM_API_KEY", "")
API_BASE = os.environ.get("LLM_API_BASE", "https://www.codexapis.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-5.4")
URL = f"{API_BASE}/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

# Real tool schemas from DeepSearch agent.json
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "ddg",
            "description": "Search DuckDuckGo or fetch page content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["search", "fetch_content"]},
                    "query": {"type": "string"},
                    "url": {"type": "string"},
                    "count": {"type": "integer"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tavily",
            "description": "High-quality web search via Tavily.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http",
            "description": "HTTP request.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "method": {"type": "string"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run bash command.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "opencli",
            "description": "Interact with websites.",
            "parameters": {
                "type": "object",
                "properties": {
                    "site": {"type": "string"},
                    "command": {"type": "string"},
                },
                "required": ["site", "command"],
            },
        },
    },
]


def make_request(messages, tools=None, max_tokens=100, label=""):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
    body_size = len(json.dumps(payload, ensure_ascii=False))
    print(f"\n[{label}] body={body_size} chars  tools={len(tools or [])}  max_tokens={max_tokens}")

    start = time.monotonic()
    try:
        resp = httpx.post(URL, headers=HEADERS, json=payload, timeout=60)
        latency = time.monotonic() - start
        print(f"  status={resp.status_code}  latency={latency:.2f}s")
        if resp.status_code == 200:
            data = resp.json()
            usage = data.get("usage", {})
            print(f"  ✓ OK  in={usage.get('prompt_tokens')} out={usage.get('completion_tokens')}")
            return True
        else:
            print(f"  ✗ ERROR: {resp.text[:200]}")
            return False
    except Exception as exc:
        latency = time.monotonic() - start
        print(f"  ✗ EXCEPTION after {latency:.2f}s: {exc}")
        return False


def main():
    print(f"API: {URL}")
    print("=" * 60)

    # Small context, no tools
    make_request(
        [{"role": "user", "content": "hi"}],
        tools=None,
        label="no-tools small",
    )

    # Small context, WITH tools
    make_request(
        [{"role": "user", "content": "hi"}],
        tools=TOOLS,
        label="with-tools small",
    )

    # Medium context, no tools
    medium = "Explain AI inference. " * 500
    make_request(
        [{"role": "user", "content": medium}],
        tools=None,
        label="no-tools medium",
    )

    # Medium context, WITH tools
    make_request(
        [{"role": "user", "content": medium}],
        tools=TOOLS,
        label="with-tools medium",
    )

    # Large context, no tools
    large = "Explain AI inference. " * 1500
    make_request(
        [{"role": "user", "content": large}],
        tools=None,
        label="no-tools large",
    )

    # Large context, WITH tools
    make_request(
        [{"role": "user", "content": large}],
        tools=TOOLS,
        label="with-tools large",
    )

    # Simulated DeepSearch context (~50k chars), WITH tools, max_tokens=4096
    sim_msgs = [{"role": "system", "content": "You are DeepSearch." * 20}]
    for i in range(8):
        sim_msgs.append({"role": "user", "content": f"Tool result {i}: " + "Lorem ipsum. " * 300})
    sim_msgs.append({"role": "user", "content": "Write a report."})
    make_request(
        sim_msgs,
        tools=TOOLS,
        max_tokens=4096,
        label="simulated-DS with-tools max_tokens=4096",
    )

    # Same but NO tools
    make_request(
        sim_msgs,
        tools=None,
        max_tokens=4096,
        label="simulated-DS no-tools max_tokens=4096",
    )

    print("\n" + "=" * 60)
    print("Compare 'with-tools' vs 'no-tools' for same context size.")
    print("If 'with-tools' fails but 'no-tools' passes, tools schemas are the trigger.")


if __name__ == "__main__":
    main()
