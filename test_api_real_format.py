#!/usr/bin/env python3
"""Debug: test API with DeepSearch's exact message format."""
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


def make_request(payload: dict, label: str) -> bool:
    body_size = len(json.dumps(payload, ensure_ascii=False))
    print(f"\n[{label}] body={body_size} chars")
    start = time.monotonic()
    try:
        resp = httpx.post(URL, headers=HEADERS, json=payload, timeout=60)
        latency = time.monotonic() - start
        print(f"  status={resp.status_code} latency={latency:.2f}s")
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

    # Test 1: Normal chat (no tools)
    make_request({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 100,
    }, "normal chat")

    # Test 2: With tools but no tool_calls in history
    make_request({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Search for something"}],
        "tools": [
            {"type": "function", "function": {"name": "search", "description": "search", "parameters": {"type": "object", "properties": {}}}}
        ],
        "max_tokens": 100,
    }, "tools no history")

    # Test 3: With tool_calls in assistant message (the problematic format)
    make_request({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a researcher."},
            {"role": "user", "content": "Research AI infra."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {
                            "name": "ddg",
                            "arguments": '{"action": "search", "query": "AI infra"}'
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_abc123",
                "name": "ddg",
                "content": "Results: vLLM, TensorRT..."
            },
        ],
        "tools": [
            {"type": "function", "function": {"name": "ddg", "description": "search", "parameters": {"type": "object", "properties": {}}}}
        ],
        "max_tokens": 100,
    }, "with tool_calls history")

    # Test 4: Multiple tool_calls + tool results (simulating 3 rounds)
    msgs = [
        {"role": "system", "content": "You are DeepSearch."},
        {"role": "user", "content": "Research AI infra inference."},
    ]
    for i in range(3):
        call_id = f"call_{i}"
        msgs.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "ddg",
                        "arguments": '{"action": "search", "query": "AI"}'
                    }
                }
            ]
        })
        msgs.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": "ddg",
            "content": f"Result {i}: " + "Lorem ipsum. " * 200,
        })
    msgs.append({"role": "user", "content": "Continue."})

    make_request({
        "model": MODEL,
        "messages": msgs,
        "tools": [
            {"type": "function", "function": {"name": "ddg", "description": "search", "parameters": {"type": "object", "properties": {}}}}
        ],
        "max_tokens": 100,
    }, "3 rounds tool_calls")

    # Test 5: With parallel_tool_calls (SDK may send this)
    make_request({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {"type": "function", "function": {"name": "a", "description": "a", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "b", "description": "b", "parameters": {"type": "object", "properties": {}}}},
        ],
        "parallel_tool_calls": True,
        "max_tokens": 100,
    }, "with parallel_tool_calls")

    # Test 6: With parallel_tool_calls=False
    make_request({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {"type": "function", "function": {"name": "a", "description": "a", "parameters": {"type": "object", "properties": {}}}},
        ],
        "parallel_tool_calls": False,
        "max_tokens": 100,
    }, "with parallel_tool_calls=False")

    # Test 7: assistant content="" instead of None
    make_request({
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "ddg", "arguments": "{}"}
                    }
                ]
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "ddg", "content": "ok"},
        ],
        "tools": [
            {"type": "function", "function": {"name": "ddg", "description": "search", "parameters": {"type": "object", "properties": {}}}}
        ],
        "max_tokens": 100,
    }, "assistant content=''")

    # Test 8: assistant content=[] (Anthropic format?)
    make_request({
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [],
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "ddg", "arguments": "{}"}
                    }
                ]
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "ddg", "content": "ok"},
        ],
        "tools": [
            {"type": "function", "function": {"name": "ddg", "description": "search", "parameters": {"type": "object", "properties": {}}}}
        ],
        "max_tokens": 100,
    }, "assistant content=[]")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
