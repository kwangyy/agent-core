---
title: Browser write-guard reset
author: Vannes
author_email: vannes@ideapad.windows
id: F_20261217_1454_browser-write-guard-reset
type: F
modules:
- openjiuwen/harness
files:
- openjiuwen/harness/tools/browser_move/playwright_runtime/execution_journal.py
- openjiuwen/harness/tools/browser_move/playwright_runtime/runtime_tools.py
designs: []
design_note: 无独立 D 设计；方向在本次任务中与用户直接确认，实施与取舍归档在本文档
---

# Browser write-guard reset

## Metadata

| Item | Value |
| --- | --- |
| Date | 2026-12-17 |
| Scope | `browser_reset_to_url` runtime helper tool, `abandoned` execution state, write-guard read exemption |
| Specs | S_05 |
| Refs | WebArena GitLab runs `glfix`/`glfix2`/`glfix3`/`gllock` (2026-12-17), deepseek-v4.1-flash, max_output_tokens 4096 |
| Test baseline | 21 new unit cases + 5 updated runtime-tool cases (47 passed with the pre-existing lean-guard case); 1 gated system case; full `tests/unit_tests/harness/tools/browser_move/` identical to HEAD baseline |

## Background

`unresolved_writes` latches the write guard whenever a dispatched action's effect stays
uncertain (`prepared` / `dispatched` / `dispatched_unknown`). Every subsequent write is then
refused with `browser_write_requires_reconciliation` / `browser_action_denied`. The guard is
correct — an unverified business effect must not be replayed blindly — but it had no exit for
the case where **no fixed read can settle the effect**: a step whose target matched no element,
whose receipt was truncated, or whose outcome simply is not observable on the current page.

A run in that state cannot act at all. Observed in the wild: one GitLab task accumulated 148
denials over 662 s and scored 0.0; another accumulated 43 denials and died with the same
unresolvable entry. The model had the right instinct — reload a known page and continue — but
reloading does not clear the journal, so the guard survived navigation.

## Data structures / state machine

A sixth terminal execution state, `abandoned`, joins `verified` / `partial` / `rejected_before_dispatch`:

```
prepared ─┐
dispatched ─┼─(reset_to_url)→ abandoned        # settled, NOT certified
dispatched_unknown ─┘
```

`abandon_pending(state, *, url, reason)` moves every entry from `unresolved_writes` into
`abandoned`, keeping the `executed` value the dispatch actually produced, and records
`abandoned_at` / `abandoned_reason` / `abandoned_at_url`. In-flight steps inside the entry
follow (`IN_FLIGHT_EXECUTION_STATES`). `abandoned_reason` is added to `_PROJECTED_ENTRY_KEYS`
so the receipt the model sees carries the stated reason.

`_awaits_resolution` needed no change: it keys off the three in-flight states, so leaving
them releases the guard as a consequence, not as a separate flag.

Task state gains `reset_to_url_count` and `reset_to_url_sequence`.

## Decisions

1. **One general escape hatch, not per-failure-mode guard fixes.** The alternative was to
   teach the journal to detect non-dispatch for each primitive (`fill_form`, `evaluate`,
   `autocomplete`, …). That is an open-ended list — every new primitive re-opens it — and each
   detector claims knowledge about the site that the runtime does not have. A reset tool is one
   bounded surface that works for any unresolvable entry, including ones not yet seen.

2. **Abandoned is settled, never verified.** The function name, the state name, the receipt's
   `note` and the tool description all say the same thing: the write may already have changed the
   site. The entry keeps its original `executed` value, so a run that walked away from an
   unverified business effect stays distinguishable from a clean one in the journal. Releasing
   the guard is a consequence of leaving the in-flight states, not a claim about the page.

3. **The escape hatch must not be a guarded write itself.** `is_write()` ends with
   `return True  # Unknown scripts cannot declare themselves read-only.` — so the new tool's own
   name fell through to "write" and the latched guard refused it before `invoke` could run. This
   was found by the first live 5-pass run, not by review: all three `browser_reset_to_url` calls
   in that run returned `rejected_before_dispatch`. Fixed by adding `reset_to_url` to
   `_READ_TOOLS`. The tool is a navigation + bookkeeping call; the journal entries it settles are
   the ones already recorded, so it creates no new uncertain effect. Two unit cases pin this
   exemption specifically, because it is the one property whose absence makes the whole feature
   inert while every other test still passes.

4. **Budget and anti-loop conditions over a free-form reload.** Three per task, refusal when
   there are no pending writes (`reset_without_pending_writes`), and refusal to reset twice
   without an intervening observation (`reset_requires_intervening_observation`). Without the
   last one a stuck model can alternate reset/retry forever; with it, each reset must be followed
   by actually looking at the page. A mandatory 1–300 character `reason` is both an audit record
   and a forcing function — the model has to state why reading cannot settle the effect.

5. **Navigation failure keeps the block.** `classify_tool_result` must report success before any
   journal mutation; otherwise `reset_navigation_failed` is raised with the guard intact. A reset
   that did not land must not release anything.

6. **The stale capture is read before `page.advance()`.** `advance()` clears the snapshot, so the
   capture being left behind is captured first and recorded as `phase_invalidated_capture`. If the
   follow-up observation fails, `decision_snapshot` is cleared rather than left holding pre-reset
   controls — stale controls presented as the new page's facts are worse than no controls.

7. **The denial names the tool that releases it.** The first cut shipped the hatch in the tool
   catalogue only, so a blocked model had to connect `browser_write_requires_reconciliation` to a
   tool description it had read once at the top of the request. Task 747 did make that connection,
   but nothing made it likely. The guard message now names `browser_reset_to_url` in the same
   payload that refuses the write, after — not instead of — the instruction to read first, and
   states that the release does not verify the effects.

   The wording is constrained by `BrowserRuntimeRail._denial_code`, which routes on substrings:
   "known url" would reclassify this denial as `browser_direct_navigation_required`, and
   "budget exhausted", "semantic", "replan", "browser_progress" and "screenshot input" each have
   their own code. A test asserts the classification stays `browser_action_denied` and that none
   of those substrings appear, because a future reword of this sentence is exactly how that
   breaks silently.

## Rejected alternatives

- **Auto-release after N denials.** Removes the model's statement of why, gives the journal no
  reason string, and releases the guard on exactly the runs that are already confused. The whole
  value of the guard is that something must deliberately take responsibility for walking away.
- **Marking the entries `rejected_before_dispatch` on reset.** That is a certification the
  runtime cannot make — it would claim the action never reached the page, which is the one thing
  the uncertain states exist to express.
- **Setting `requires_verification=True` and letting a later read clear it.** `requires_verification`
  is never set `True` anywhere in the current code; introducing the first writer of that flag for
  this path would create a second, parallel release mechanism next to `_awaits_resolution`.
- **Reusing `browser_page_action navigate`.** Overloading ordinary navigation with guard-release
  semantics makes every navigation a potential release and removes the mandatory reason. Kept
  separate, and the tool description points ordinary navigation back at `browser_page_action`.

## Verification

- **Unit**: 18 new cases cover guard release, abandoned ≠ verified, settled entries untouched,
  receipt field naming, the happy path (`page.advance(url=...)` once, `phase_invalidated_capture`
  set), all four refusal paths, malformed requests, and failed navigation keeping the block.
  Combined with the updated runtime-tool cases: **38 passed**.
- **Negative control**: reverting only the `_READ_TOOLS` line leaves **2 failed, 16 passed** —
  exactly `test_the_escape_hatch_is_not_itself_a_guarded_write` and
  `test_prepare_admits_the_reset_tool_while_the_guard_is_latched`. The fix line is load-bearing
  and the tests prove it.
- **Regression**: full `tests/unit_tests/harness/tools/browser_move/` compared against a HEAD
  worktree baseline, four separate runs — identical result on both sides, no new failures.
- **System (deterministic)**: `tests/system_tests/.../test_browser_write_guard_reset.py`, gated
  behind `RUN_BROWSER_GUARD_SYSTEM_TEST=1`, drives a real Chromium over CDP with a scripted model:
  a genuine `SyntaxError` from `browser_evaluate` → next write DENIED → `browser_reset_to_url`
  ADMITTED with `abandoned_writes` → next write `acknowledged`. **5/5 assertions pass, three
  consecutive identical runs.** Against the reverted build the same test fails 3 of 5, reproducing
  the live denial exactly.
- **Live**: WebArena GitLab task 747 latched (18 denials), called `browser_reset_to_url` once with
  the reason "Earlier autocomplete step was marked dispatched_unknown though it matched no element;
  a fixed read shows no member was added", and completed — **1.0 in 98 s**, against a historical
  latched run of 0.0 in 662 s with 148 denials. Across 60 post-fix task-runs the guard latched
  twice; no reset call was ever refused.
- **Denial pointer**: reverting only the added sentence leaves exactly
  `test_the_denial_names_the_tool_that_can_release_it` and
  `test_the_denial_does_not_present_the_reset_as_a_verification` failing, 19 passing. The
  pre-existing `test_browser_lean_guards` case matches on the unchanged
  `browser_write_requires_reconciliation` prefix and still passes.

## Known gaps

- The latch rate itself dropped from roughly 4-in-6 to 2-in-60 between the historical traces and
  these runs, and the cause is **not attributed**. The GitLab skill's evaluate guard was checked
  and refuted as the explanation (it predates the historical runs). Site drift versus a pristine
  reset is plausible but unverified. The reproduction hunt was stopped at 60 runs rather than
  continued as a lottery, so the feature's live evidence rests on the two latches that did occur
  plus the deterministic system test.
- `autocomplete` steps can latch even though `action.py` pre-seeds `item.executed` for
  non-preflight ops. Task 747 latched on exactly such a step. The reason an `autocomplete` that
  matched no element still reaches `dispatched_unknown` is not yet traced; the reset tool settles
  it either way, which is the point of a general hatch, but the underlying non-dispatch detection
  remains open (Tier 1 in the earlier analysis).
- The system test launches Chromium directly over CDP instead of through `TaskBrowser`, because
  the arena venv has no `playwright` package. It therefore exercises the runtime and the journal,
  not the host's browser provisioning path.
- `browser_capabilities.py` gates MCP primitives only, so no catalog entry was needed for a
  runtime helper tool. If helper tools ever become capability-gated, this tool needs an entry.
