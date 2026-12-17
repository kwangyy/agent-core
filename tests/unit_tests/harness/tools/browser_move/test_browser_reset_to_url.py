# coding: utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""browser_reset_to_url: release the write block by recording an abandonment, never a verification."""
# pylint: disable=protected-access

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from openjiuwen.harness.tools.browser_move.playwright_runtime.execution_journal import (
    abandon_pending,
    is_write,
)
from openjiuwen.harness.tools.browser_move.playwright_runtime.execution_journal import prepare as journal_prepare
from openjiuwen.harness.tools.browser_move.playwright_runtime.phase_contract import unresolved_writes
from openjiuwen.harness.tools.browser_move.playwright_runtime.runtime_tools import (
    _RESET_MAX_PER_TASK,
    BrowserResetToUrlTool,
)

STATE_KEY = "__browser_phase_budget_state__"
URL = "http://site.test/dashboard"


def _pending_entry(call_id="c1", tool="browser_evaluate"):
    """One journal entry in exactly the state the write guard latches on."""
    return {
        "call_id": call_id, "tool": tool, "impact": "unknown",
        "execution_state": "dispatched_unknown", "executed": None,
        "steps": [{"index": 0, "op": "evaluate", "impact": "unknown",
                   "execution_state": "dispatched_unknown", "executed": None}],
    }


def _state(entries=None, **extra):
    state = {"goal": "test", "task_id": "test", "execution_journal": list(entries or [])}
    state.update(extra)
    return state


class _FakeSession:
    def __init__(self, state):
        self._state = {STATE_KEY: state}

    def get_state(self, key, default=None):
        return self._state.get(key, default)

    def set_state(self, key, value):
        self._state[key] = value

    def get_session_id(self):
        return "s1"


def _runtime():
    runtime = MagicMock()
    page = MagicMock()
    page.export_decision_observation.return_value = {"capture_id": "cap-before"}
    page.export_summary.return_value = {"generation_id": "g2", "url": URL}
    runtime.ensure_page_state.return_value = page
    runtime.call_playwright_tool = AsyncMock(return_value={"ok": True})
    runtime.classify_tool_result.return_value = {"success": True}
    runtime.capture_browser_metadata = AsyncMock(return_value=({"controls": []}, None))
    return runtime, page


def _invoke(runtime, state, inputs):
    tool = BrowserResetToUrlTool(runtime)
    return asyncio.run(tool.invoke(inputs, session=_FakeSession(state)))


# --- abandon_pending itself -------------------------------------------------

def test_abandon_pending_releases_the_write_guard():
    state = _state([_pending_entry()])
    assert unresolved_writes(state), "fixture must start latched"
    abandon_pending(state, url=URL, reason="script never ran")
    assert unresolved_writes(state) == []


def test_abandon_pending_records_abandoned_not_verified():
    state = _state([_pending_entry()])
    abandon_pending(state, url=URL, reason="script never ran")
    entry = state["execution_journal"][0]
    assert entry["execution_state"] == "abandoned"
    assert entry["execution_state"] != "verified"
    assert entry["abandoned_reason"] == "script never ran"
    assert entry["abandoned_at_url"] == URL
    # The uncertainty is preserved: we never claim the write did not happen.
    assert entry["executed"] is None
    assert entry["steps"][0]["execution_state"] == "abandoned"
    assert "effect_verified" not in entry["steps"][0]


def test_abandon_pending_leaves_settled_entries_alone():
    settled = {"call_id": "c0", "tool": "browser_click", "impact": "local_ui",
               "execution_state": "acknowledged", "executed": True, "steps": []}
    state = _state([settled, _pending_entry()])
    abandoned = abandon_pending(state, url=URL, reason="r")
    assert [e["call_id"] for e in abandoned] == ["c1"]
    assert state["execution_journal"][0]["execution_state"] == "acknowledged"


def test_abandon_pending_returns_a_receipt_naming_each_entry():
    state = _state([_pending_entry("c1"), _pending_entry("c2", "browser_fill_form")])
    abandoned = abandon_pending(state, url=URL, reason="r")
    assert {e["call_id"] for e in abandoned} == {"c1", "c2"}
    assert {e["tool"] for e in abandoned} == {"browser_evaluate", "browser_fill_form"}
    assert all(e["abandoned_reason"] == "r" for e in abandoned)


# --- the tool ---------------------------------------------------------------

def test_reset_clears_the_block_and_advances_the_generation():
    runtime, page = _runtime()
    state = _state([_pending_entry()])
    out = _invoke(runtime, state, {"url": URL, "reason": "evaluate threw before dispatch"})
    assert out.success, out.error
    assert unresolved_writes(state) == []
    runtime.call_playwright_tool.assert_awaited_once_with("browser_navigate", {"url": URL})
    page.advance.assert_called_once_with(url=URL)
    # The capture being left behind is invalidated so stale controls cannot be reused.
    assert state["phase_invalidated_capture"] == "cap-before"
    assert [e["call_id"] for e in out.data["abandoned_writes"]] == ["c1"]
    assert out.data["resets_remaining"] == _RESET_MAX_PER_TASK - 1
    assert "not verified" in out.data["note"]


def test_reset_refuses_when_nothing_is_pending():
    runtime, _ = _runtime()
    out = _invoke(runtime, _state(), {"url": URL, "reason": "just moving"})
    assert not out.success
    assert "reset_without_pending_writes" in out.error
    runtime.call_playwright_tool.assert_not_awaited()


def test_reset_is_capped_per_task():
    runtime, _ = _runtime()
    state = _state([_pending_entry()], reset_to_url_count=_RESET_MAX_PER_TASK)
    out = _invoke(runtime, state, {"url": URL, "reason": "again"})
    assert not out.success
    assert "reset_budget_exhausted" in out.error
    assert unresolved_writes(state), "a refused reset must not release the guard"


def test_reset_requires_an_observation_between_uses():
    runtime, _ = _runtime()
    state = _state([_pending_entry()], reset_to_url_count=1, reset_to_url_sequence=7,
                   phase_observation_sequence=7)
    out = _invoke(runtime, state, {"url": URL, "reason": "again"})
    assert not out.success
    assert "reset_requires_intervening_observation" in out.error

    state["phase_observation_sequence"] = 8
    assert _invoke(runtime, state, {"url": URL, "reason": "again"}).success


@pytest.mark.parametrize("inputs,expected", [
    ({"url": "ftp://site.test/x", "reason": "r"}, "invalid_reset_url"),
    ({"url": "/relative/path", "reason": "r"}, "invalid_reset_url"),
    ({"url": "http://user:pw@site.test/x", "reason": "r"}, "invalid_reset_url"),
    ({"url": URL, "reason": "   "}, "reset_requires_reason"),
    ({"url": URL}, "invalid_reset_arguments"),
    ({"url": URL, "reason": "r", "extra": 1}, "invalid_reset_arguments"),
])
def test_reset_rejects_malformed_requests(inputs, expected):
    runtime, _ = _runtime()
    out = _invoke(runtime, _state([_pending_entry()]), inputs)
    assert not out.success
    assert expected in out.error


def test_failed_navigation_keeps_the_block():
    runtime, _ = _runtime()
    runtime.classify_tool_result.return_value = {"success": False}
    state = _state([_pending_entry()])
    out = _invoke(runtime, state, {"url": URL, "reason": "r"})
    assert not out.success
    assert unresolved_writes(state), "the guard must survive a navigation that did not land"


def test_the_escape_hatch_is_not_itself_a_guarded_write():
    """Regression: the guard refused browser_reset_to_url before its invoke could run."""
    assert not is_write("mcp_browser_reset_to_url", {"url": URL, "reason": "r"})
    assert not is_write("browser_reset_to_url", {"url": URL, "reason": "r"})
    # The tools it exists to recover from must stay guarded.
    assert is_write("browser_evaluate", {"function": "() => {}"})
    assert is_write("browser_fill_form", {"fields": []})


# --- the production failure: the guard refused the escape hatch itself ---------

def _prepare_call(tool_name, args):
    return SimpleNamespace(
        tool_call=SimpleNamespace(id=f"c-{tool_name}"), tool_name=tool_name, tool_args=dict(args)
    )


def _latched_session():
    state = _state([_pending_entry()])
    session = _FakeSession(state)
    assert unresolved_writes(state), "fixture must start latched"
    return session, state


def test_prepare_admits_the_reset_tool_while_the_guard_is_latched():
    """The exact path that denied all three calls in 754_glfix4."""
    session, _ = _latched_session()
    runtime, _ = _runtime()
    # Must not raise browser_write_requires_reconciliation.
    journal_prepare(session, _prepare_call("mcp_browser_reset_to_url",
                                          {"url": URL, "reason": "evaluate threw"}), runtime)


def test_prepare_still_refuses_the_tools_the_reset_recovers_from():
    session, _ = _latched_session()
    runtime, _ = _runtime()
    for tool, args in (("mcp_browser_evaluate", {"function": "() => 1"}),
                       ("mcp_browser_fill_form", {"fields": [{"name": "n", "value": "v"}]})):
        with pytest.raises(ValueError, match="browser_write_requires_reconciliation"):
            journal_prepare(session, _prepare_call(tool, args), runtime)


def _denial_message():
    """The exact ValueError text a latched guard raises, as the model receives it."""
    session, _ = _latched_session()
    runtime, _ = _runtime()
    with pytest.raises(ValueError) as caught:
        journal_prepare(session, _prepare_call("mcp_browser_evaluate", {"function": "() => 1"}), runtime)
    return str(caught.value)


def test_the_denial_names_the_tool_that_can_release_it():
    """Without this the model only learns of the hatch from the tool catalogue, never from the block."""
    message = _denial_message()
    assert "browser_reset_to_url" in message


def test_the_denial_does_not_present_the_reset_as_a_verification():
    message = _denial_message()
    assert "without verifying" in message
    assert "fixed reads" in message  # Reading first is still the instruction that comes before the hatch.


def test_the_denial_still_classifies_as_browser_action_denied():
    """_denial_code routes on substrings: 'known url' would reroute this to direct-navigation."""
    from openjiuwen.harness.tools.browser_move.playwright_runtime.runtime import BrowserRuntimeRail

    message = _denial_message()
    assert BrowserRuntimeRail._denial_code(message) == "browser_action_denied"
    for hijacking_substring in ("known url", "budget exhausted", "semantic", "replan",
                                "browser_progress", "screenshot input"):
        assert hijacking_substring not in message.lower()
