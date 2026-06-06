#!/usr/bin/env python3
"""Debug API stability: test with increasing payload sizes."""
from __future__ import annotations

import json
import os
import sys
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


def make_request(messages: list[dict], label: str) -> dict:
    """Send one request and report result."""
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 100,
    }
    body_size = len(json.dumps(payload, ensure_ascii=False))
    print(f"\n[{label}] body_size={body_size} chars, messages={len(messages)}")

    start = time.monotonic()
    try:
        resp = httpx.post(URL, headers=HEADERS, json=payload, timeout=60)
        latency = time.monotonic() - start
        print(f"  status={resp.status_code} latency={latency:.2f}s")
        if resp.status_code == 200:
            data = resp.json()
            usage = data.get("usage", {})
            print(f"  ✓ OK  input_tokens={usage.get('prompt_tokens')} "
                  f"output_tokens={usage.get('completion_tokens')}")
            return {"ok": True, "data": data}
        else:
            print(f"  ✗ ERROR: {resp.text[:200]}")
            return {"ok": False, "error": resp.text[:300]}
    except Exception as exc:
        latency = time.monotonic() - start
        print(f"  ✗ EXCEPTION after {latency:.2f}s: {exc}")
        return {"ok": False, "error": str(exc)}


def main():
    print(f"API endpoint: {URL}")
    print(f"Model: {MODEL}")
    print("=" * 60)

    # Test 1: tiny request
    make_request(
        [{"role": "user", "content": "hi"}],
        "tiny (1 msg)",
    )

    # Test 2: medium request (~10k chars)
    medium_text = "Explain AI inference. " * 500
    make_request(
        [{"role": "system", "content": "You are a researcher."},
         {"role": "user", "content": medium_text}],
        "medium (~10k chars)",
    )

    # Test 3: large request (~30k chars)
    large_text = "Explain AI inference optimization. " * 1500
    make_request(
        [{"role": "system", "content": "You are a researcher."},
         {"role": "user", "content": large_text}],
        "large (~30k chars)",
    )

    # Test 4: very large request (~60k chars)
    huge_text = "Explain LLM serving infrastructure. " * 3000
    make_request(
        [{"role": "system", "content": "You are a researcher." * 10},
         {"role": "user", "content": huge_text}],
        "huge (~60k chars)",
    )

    # Test 5: simulate DeepSearch context (~90k chars)
    tool_results = []
    for i in range(10):
        content = f"Tool result {i}: " + "Lorem ipsum dolor sit amet. " * 800
        tool_results.append({"role": "user", "content": content[:5000]})

    make_request(
        [{"role": "system", "content": "You are DeepSearch." * 20}]
        + tool_results
        + [{"role": "user", "content": "Write a research report."}],
        "simulated DeepSearch (~50k chars)",
    )

    # Test 6: concurrent requests
    print("\n[concurrent] Sending 3 requests in parallel...")
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futures = [
            ex.submit(make_request, [{"role": "user", "content": "hello " * 100}], f"concurrent-{i}")
            for i in range(3)
        ]
        for f in concurrent.futures.as_completed(futures):
            pass

    print("\n" + "=" * 60)
    print("Done. If 'huge' or 'simulated' tests fail, it's a payload size issue.")
    print("If concurrent tests fail, it's a rate-limit or connection issue.")


if __name__ == "__main__":
    main()
