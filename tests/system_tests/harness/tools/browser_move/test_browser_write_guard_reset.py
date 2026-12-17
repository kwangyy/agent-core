# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#!/usr/bin/env python
"""Deterministic system check for browser_reset_to_url against a live WebArena GitLab.

No LLM: a scripted model issues a fixed tool sequence that reproduces the 751A
failure (syntax-error browser_evaluate arms the write guard), then asserts the
guard blocks the next write, that browser_reset_to_url is admitted and clears
the block, and that the following write is admitted again.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid

import pytest

import socket
import subprocess
import tempfile
import time
import urllib.request

from openjiuwen.core.foundation.llm import Model, ModelClientConfig, ModelRequestConfig  # noqa: E402
from openjiuwen.core.foundation.llm.schema.message import AssistantMessage  # noqa: E402
from openjiuwen.core.foundation.llm.schema.tool_call import ToolCall  # noqa: E402
from openjiuwen.core.runner import Runner  # noqa: E402
from openjiuwen.harness.subagents.browser_agent import (  # noqa: E402
    DEFAULT_BROWSER_AGENT_SYSTEM_PROMPT,
    create_browser_agent,
)

GITLAB = os.environ.get("GITLAB_BASE", "http://157.230.85.206:8023")
BAD_SCRIPT = "() => { return (1; }"          # SyntaxError: never executes (the 751A shape)
GOOD_SCRIPT = "() => document.title"          # valid, but still an unknown-impact write


class Chromium:
    """Headless Chromium with a CDP endpoint; no Playwright import needed here."""

    def __init__(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.profile = tempfile.mkdtemp(prefix="guardtest_profile_")
        self.proc = None

    @property
    def cdp_url(self):
        return f"http://127.0.0.1:{self.port}"

    def start(self):
        chrome = os.environ.get("CHROME_PATH") or _find_chrome()
        args = [chrome, "--headless=new", f"--remote-debugging-port={self.port}",
                "--remote-debugging-address=127.0.0.1", f"--user-data-dir={self.profile}",
                "--window-size=1280,720", "--no-first-run", "--no-default-browser-check",
                "--disable-features=Translate", "about:blank"]
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            args.insert(1, "--no-sandbox")
        self.proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                urllib.request.urlopen(f"{self.cdp_url}/json/version", timeout=2).read()
                return
            except Exception:
                time.sleep(0.3)
        raise RuntimeError("chromium CDP did not come up")

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()


def _find_chrome():
    import glob
    hits = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux64/chrome")))
    if not hits:
        raise RuntimeError("no chromium found under ~/.cache/ms-playwright")
    return hits[-1]


def _pick(tools, suffix):
    for tool in tools or []:
        name = getattr(tool, "name", None) or (tool.get("name") if isinstance(tool, dict) else "")
        if str(name).endswith(suffix):
            return str(name)
    raise AssertionError(f"no registered tool ending in {suffix}; saw "
                         f"{[getattr(t, 'name', None) or t.get('name') for t in (tools or [])]}")


class ScriptedModel:
    """Replays a fixed tool sequence and records every tool result it is shown.

    Deliberately NOT a Model subclass: create_browser_agent rebuilds any real
    Model subclass as a plain Model (discarding overrides) and only preserves
    duck-typed test doubles.
    """

    def __init__(self):
        self.model_client_config = ModelClientConfig(
            client_provider="OpenAI", api_key="mock-api-key", api_base="http://127.0.0.1:1",
        )
        self.model_config = ModelRequestConfig(model="scripted-test-model")
        self.step = 0
        self.results: list[str] = []

    def _plan(self, tools):
        navigate, evaluate = _pick(tools, "browser_navigate"), _pick(tools, "browser_evaluate")
        return [
            (navigate, {"url": f"{GITLAB}/projects/new"}),
            (evaluate, {"function": BAD_SCRIPT}),                      # arm the guard
            (evaluate, {"function": GOOD_SCRIPT}),                     # must be DENIED
            ("browser_reset_to_url", {"url": f"{GITLAB}/projects/new",
                                      "reason": "syntax-error evaluate left an unknown write"}),
            (evaluate, {"function": GOOD_SCRIPT}),                     # must be ADMITTED
        ]

    async def invoke(self, messages, *, tools=None, **kwargs) -> AssistantMessage:
        for message in reversed(list(messages or [])):
            role = getattr(message, "role", None) or (message.get("role") if isinstance(message, dict) else "")
            if role == "tool":
                content = getattr(message, "content", None)
                if content is None and isinstance(message, dict):
                    content = message.get("content")
                self.results.append(str(content))
                break
        plan = self._plan(tools)
        if self.step >= len(plan):
            return AssistantMessage(content="done", finish_reason="stop")
        name, args = plan[self.step]
        self.step += 1
        return AssistantMessage(
            content="", finish_reason="tool_calls",
            tool_calls=[ToolCall(id=f"call-{uuid.uuid4().hex[:8]}", type="function",
                                 name=name, arguments=json.dumps(args))],
        )

    async def stream(self, messages, *, tools=None, **kwargs):
        yield await self.invoke(messages, tools=tools, **kwargs)


async def main() -> int:
    browser = Chromium()
    browser.start()
    print(f"chromium: {browser.cdp_url}", flush=True)
    model = ScriptedModel()
    agent = create_browser_agent(
        model,
        system_prompt=DEFAULT_BROWSER_AGENT_SYSTEM_PROMPT["en"],
        language="en",
        max_iterations=12,
        browser_instance={"key": f"guardtest-{uuid.uuid4().hex[:6]}",
                          "driver_mode": "remote", "cdp_url": browser.cdp_url},
    )
    try:
        await Runner.start()
        await agent.ensure_initialized()
        out = await Runner.run_agent(
            agent, {"query": "Run the scripted browser checks."},
            session=f"guardtest-{uuid.uuid4().hex[:6]}",
        )
        print(f"agent result: {str(out)[:200]}", flush=True)
    finally:
        try:
            browser.stop()
        except Exception:
            pass
    for i, raw in enumerate(model.results):
        print(f"--- result {i}: {raw[:400]}", flush=True)
    return _assert(model.results)


def _assert(results) -> int:
    def denied(text):
        return "browser_write_requires_reconciliation" in text or '"denied": true' in text

    checks, failures = [], []
    # results[0] navigate, [1] bad evaluate, [2] write attempt, [3] reset, [4] write retry
    if len(results) < 5:
        print(f"FAIL: expected 5 tool results, got {len(results)}")
        return 1
    for label, cond in (
        ("arming evaluate was not itself denied", not denied(results[1])),
        ("write after arming is DENIED by the guard", denied(results[2])),
        ("browser_reset_to_url is ADMITTED (not denied)", not denied(results[3])),
        ("reset reports abandoned writes", "abandoned_writes" in results[3]),
        ("write after reset is ADMITTED", not denied(results[4])),
    ):
        checks.append((label, cond))
        if not cond:
            failures.append(label)
    for label, cond in checks:
        print(f"[{'PASS' if cond else 'FAIL'}] {label}")
    return 1 if failures else 0

def _system_tests_enabled() -> bool:
    return (os.getenv("RUN_BROWSER_GUARD_SYSTEM_TEST") or "").strip().lower() in {"1", "true", "yes", "on"}


@pytest.mark.skipif(
    not _system_tests_enabled(),
    reason="Set RUN_BROWSER_GUARD_SYSTEM_TEST=1 (and GITLAB_BASE) to run the live write-guard reset check.",
)
def test_reset_to_url_releases_the_write_guard_against_a_live_site() -> None:
    """Reproduces 751A: a syntax-error evaluate latches the guard; the reset must clear it.

    Negative control: reverting the ``reset_to_url`` entry in ``_READ_TOOLS`` makes
    the last three assertions fail, because the guard then refuses the escape hatch
    itself before its invoke can run.
    """
    assert asyncio.run(main()) == 0
