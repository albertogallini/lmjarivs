"""
Unit tests for cli.assistant -- the lightweight general-purpose voice/text
assistant (Jarvis), its skills-system wiring (see cli.skills), and its
deterministic tool-failure nudge (see _looks_like_tool_failure).

Run with: python -m pytest tests/test_assistant.py -v
"""
import asyncio
import json

from cli import assistant


class TestLooksLikeToolFailure:
    def test_bracketed_error_markers_are_detected(self):
        assert assistant._looks_like_tool_failure("[search error: HTTP 403]")
        assert assistant._looks_like_tool_failure("[Drive search error: timeout]")
        assert assistant._looks_like_tool_failure("[error reading foo.txt: not found]")
        assert assistant._looks_like_tool_failure("[Impossibile caricare la pagina: HTTP Error 403: Forbidden]")
        assert assistant._looks_like_tool_failure("[no results]")

    def test_known_phrase_markers_without_brackets_are_detected(self):
        assert assistant._looks_like_tool_failure("Nessun risultato trovato sul web per: 'x'.")
        assert assistant._looks_like_tool_failure("No Drive files found for: 'x'.")

    def test_each_mcp_servers_own_zero_result_phrasing_is_detected(self):
        """Regression: diagnosed live -- Gmail's own "No messages found for
        query: ..." zero-result message wasn't on the marker list at all,
        so a malformed/over-constrained query silently produced a
        confidently wrong final answer instead of triggering the existing
        failure nudge. Added every MCP server's own phrasing, not just
        Gmail's."""
        assert assistant._looks_like_tool_failure("No messages found for query: 'newer_than:1d older_than:2d'.")
        assert assistant._looks_like_tool_failure("No events found in that window.")
        assert assistant._looks_like_tool_failure("No GitHub repositories found for: 'x'.")
        assert assistant._looks_like_tool_failure("No GitHub code results found for: 'x'.")

    def test_normal_successful_content_is_not_flagged(self):
        assert not assistant._looks_like_tool_failure(
            "Risultati della ricerca web per 'bitcoin price':\n\n1. Titolo: ...")
        assert not assistant._looks_like_tool_failure("3 upcoming calendar events found.")

    def test_empty_or_none_content_is_not_flagged(self):
        assert not assistant._looks_like_tool_failure("")
        assert not assistant._looks_like_tool_failure(None)


class TestHandleInjectsFailureNudge:
    """
    Regression: diagnosed live -- asked for Bitcoin's current price,
    search_web's page-fetch for the top result failed outright (HTTP
    403), yet the model's final answer still stated a precise invented
    price and 24h change, falsely attributed to a named source that never
    appeared in the actual tool result. The passive system-prompt
    instruction not to do this (tool-retry-variants.md) was already
    present and was NOT enough on its own -- confirmed by re-running the
    exact same live question against the real model with only that fix in
    place, which still confabulated. This nudge is injected deterministically
    right after a failing tool call, not left to the model noticing on its own.
    """

    def test_failing_tool_result_injects_a_nudge_before_the_next_round(self, tmp_path, monkeypatch):
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) == 1:
                return None, [{
                    "id": "c1", "type": "function",
                    "function": {"name": "search_web", "arguments": json.dumps({"query": "x"})},
                }], None
            return "I couldn't confirm that.", None, None

        async def fake_dispatch_tool_call(tc, root, show=False):
            return [{"role": "tool", "tool_call_id": tc["id"], "content": "[search error: HTTP 403]"}]

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(assistant.cli_tools, "dispatch_tool_call", fake_dispatch_tool_call)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("what's the price?", "m", 100, noop, tmp_path))
        assert reply == "I couldn't confirm that."
        # the SECOND round's messages (what the model actually saw before
        # answering) must include the forced nudge right after the tool result
        second_round_contents = [m.get("content") for m in rounds[1]]
        assert any(isinstance(c, str) and "do not state a specific fact" in c for c in second_round_contents)

    def test_successful_tool_result_injects_no_nudge(self, tmp_path, monkeypatch):
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) == 1:
                return None, [{
                    "id": "c1", "type": "function",
                    "function": {"name": "search_web", "arguments": json.dumps({"query": "x"})},
                }], None
            return "Here's what I found.", None, None

        async def fake_dispatch_tool_call(tc, root, show=False):
            return [{"role": "tool", "tool_call_id": tc["id"], "content": "Real search results here."}]

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(assistant.cli_tools, "dispatch_tool_call", fake_dispatch_tool_call)

        async def noop(task):
            return ""

        asyncio.run(assistant.handle("what's the price?", "m", 100, noop, tmp_path))
        second_round_contents = [m.get("content") for m in rounds[1]]
        assert not any(isinstance(c, str) and "do not state a specific fact" in c for c in second_round_contents)

    def test_delegate_to_coding_squad_result_is_not_checked_for_failure_markers(self, tmp_path, monkeypatch):
        """delegate_to_coding_squad's result goes through a different code
        path (not cli_tools.dispatch_tool_call) -- confirm a squad result
        that happens to start with '[' doesn't spuriously trigger the nudge."""
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) == 1:
                return None, [{
                    "id": "c1", "type": "function",
                    "function": {"name": "delegate_to_coding_squad", "arguments": json.dumps({"task": "x"})},
                }], None
            return "Done.", None, None

        async def fake_run_coding_task(task):
            return "[squad] built it successfully"

        async def fake_ensure_role_model(model, context_tokens=None):
            return True

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(assistant.coding_agent, "ensure_role_model", fake_ensure_role_model)

        asyncio.run(assistant.handle("build something", "m", 100, fake_run_coding_task, tmp_path))
        second_round_contents = [m.get("content") for m in rounds[1]]
        assert not any(isinstance(c, str) and "do not state a specific fact" in c for c in second_round_contents)


class TestLooksLikeLearnRequest:
    def test_english_phrasings_are_detected(self):
        assert assistant._looks_like_learn_request("please learn from this mistake")
        assert assistant._looks_like_learn_request("remember this for next time")

    def test_italian_phrasings_are_detected(self):
        assert assistant._looks_like_learn_request("impara da questo errore")
        assert assistant._looks_like_learn_request("ricordati di questo")
        assert assistant._looks_like_learn_request("ricordalo per la prossima volta")

    def test_unrelated_text_is_not_flagged(self):
        assert not assistant._looks_like_learn_request("what's the weather today?")
        assert not assistant._looks_like_learn_request("")


class TestHandleNudgesWhenLearningRequestedButNoToolCalled:
    """
    Regression: diagnosed live, twice independently (Gmail's and
    search_web's own failures in a real end-to-end test) -- asked to
    learn from a mistake, the model verbally agreed ("I'll remember
    that") as plain text with NO tool call at all; propose_skill_update
    was never invoked despite the stated intent. The system prompt
    already instructs it to call propose_skill_update after a
    correction -- that alone was not reliable enough.
    """

    def test_no_tool_call_plus_learn_request_forces_one_more_round(self, tmp_path, monkeypatch):
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) == 1:
                return "I'll remember that for next time!", None, None
            return "Okay, actually saving it now.", None, None

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle(
            "That's wrong -- please learn from this mistake.", "m", 100, noop, tmp_path))
        assert reply == "Okay, actually saving it now."
        assert len(rounds) == 2
        second_round_contents = [m.get("content") for m in rounds[1]]
        assert any(isinstance(c, str) and "you did not call propose_skill_update" in c
                   for c in second_round_contents)

    def test_nudge_fires_at_most_once_per_turn(self, tmp_path, monkeypatch):
        rounds = []

        # Deliberately not a "let me/I'll ..." phrase -- that would also
        # trip the separate unfinished-narration nudge (its own test
        # class below), which is correct but would make THIS test about
        # two mechanisms' interaction instead of isolating this one.
        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            return "Noted, thanks.", None, None

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle(
            "Please learn from this.", "m", 100, noop, tmp_path))
        # nudged once (round 2), then accepted as final on round 2's own reply
        assert len(rounds) == 2
        assert reply == "Noted, thanks."

    def test_no_nudge_when_learning_was_not_requested(self, tmp_path, monkeypatch):
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            return "Here's the answer.", None, None

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("What's the weather like?", "m", 100, noop, tmp_path))
        assert reply == "Here's the answer."
        assert len(rounds) == 1

    def test_no_nudge_when_propose_skill_update_was_already_called(self, tmp_path, monkeypatch):
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) == 1:
                return None, [{
                    "id": "c1", "type": "function",
                    "function": {"name": "propose_skill_update", "arguments": "{}"},
                }], None
            return "Saved it.", None, None

        async def fake_dispatch_tool_call(tc, root, show=False):
            return [{"role": "tool", "tool_call_id": tc["id"], "content": "[draft saved]"}]

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(assistant.cli_tools, "dispatch_tool_call", fake_dispatch_tool_call)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("Please learn from this.", "m", 100, noop, tmp_path))
        assert reply == "Saved it."
        # exactly 2 rounds -- the tool-call round, then the plain-text final
        # round -- with NO extra forced nudge round on top of that
        assert len(rounds) == 2
        second_round_contents = [m.get("content") for m in rounds[1]]
        assert not any(isinstance(c, str) and "you did not call propose_skill_update" in c
                       for c in second_round_contents)


class TestLooksLikeUnfinishedNarration:
    def test_dangling_let_me_with_no_question_mark_is_flagged(self):
        assert assistant._looks_like_unfinished_narration(
            "Found one email from Amazon. Let me get the full content to provide more details.")

    def test_dangling_ill_before_drafting_is_flagged(self):
        assert assistant._looks_like_unfinished_narration(
            "I found Marco Orsi's latest email. Let me fetch the full content to make sure I have "
            "all the details before drafting the reply.")

    def test_a_question_offering_to_go_further_is_not_flagged(self):
        assert not assistant._looks_like_unfinished_narration(
            "Would you like me to open the full email for you to read?")

    def test_a_complete_answer_with_no_narration_is_not_flagged(self):
        assert not assistant._looks_like_unfinished_narration(
            "No emails were found mentioning invoice or fattura in the last week.")

    def test_empty_text_is_not_flagged(self):
        assert not assistant._looks_like_unfinished_narration("")


class TestHandleNudgesOnUnfinishedNarration:
    """
    Regression: diagnosed live across a batch of real Gmail-MCP challenges
    -- a round with no tool call can end in a dangling first-person plan
    ("Let me fetch the full content...") instead of a real answer or the
    tool call it describes. Worst real case: asked to draft an email
    reply, the model said it would draft one and never called
    create_email_draft at all -- the loop returned the dangling sentence
    as if it were a finished answer.
    """

    def test_dangling_narration_forces_one_more_round(self, tmp_path, monkeypatch):
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) == 1:
                return "Found it. Let me fetch the full content to make sure I have the details.", None, None
            return "Here's the full content: ...", None, None

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("Find that email and summarize it.", "m", 100, noop, tmp_path))
        assert reply == "Here's the full content: ..."
        assert len(rounds) == 2
        second_round_contents = [m.get("content") for m in rounds[1]]
        assert any(isinstance(c, str) and "didn't actually call a tool or finish answering" in c
                   for c in second_round_contents)

    def test_nudge_fires_at_most_twice_per_turn(self, tmp_path, monkeypatch):
        """
        Bounded to 2, not 1: confirmed live across a batch of real
        GitHub-MCP challenges that the same dangling-narration pattern can
        recur a second time later in the same turn (a fuzzy code search
        that keeps refining its own query wording) -- a purely one-shot
        nudge let that second occurrence slip through uncaught.
        """
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            return "Let me get the full content to provide more details.", None, None

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("Find that email.", "m", 100, noop, tmp_path))
        # nudged twice (rounds 2 and 3), then accepted as final rather than looping forever
        assert len(rounds) == 3
        assert reply == "Let me get the full content to provide more details."

    def test_a_complete_answer_is_not_nudged(self, tmp_path, monkeypatch):
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            return "Here's the answer.", None, None

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("What's the weather like?", "m", 100, noop, tmp_path))
        assert reply == "Here's the answer."
        assert len(rounds) == 1


class TestHandleNudgesOnRepeatedToolCall:
    """
    Regression: diagnosed live -- asked what's inside a Drive folder, the
    model found and listed the right folder's contents by round 3, then
    called the exact same tool with identical arguments 3 more times in a
    row instead of answering with what it already had, burning the whole
    round budget and ending in the generic failure fallback despite
    already holding a perfectly good answer.
    """

    def test_identical_repeated_tool_call_forces_one_more_round(self, tmp_path, monkeypatch):
        rounds = []
        call_args = json.dumps({"query": "'abc123' in parents"})

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) <= 2:
                return None, [{
                    "id": f"c{len(rounds)}", "type": "function",
                    "function": {"name": "search_drive_files", "arguments": call_args},
                }], None
            return "Here's what's in the folder.", None, None

        async def fake_dispatch_tool_call(tc, root, show=False):
            return [{"role": "tool", "tool_call_id": tc["id"], "content": "file1.pdf, file2.pdf"}]

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(assistant.cli_tools, "dispatch_tool_call", fake_dispatch_tool_call)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("What's in that folder?", "m", 100, noop, tmp_path))
        assert reply == "Here's what's in the folder."
        # round 1: first call (not yet a repeat); round 2: identical call,
        # recognized as a repeat and nudged; round 3: final answer
        assert len(rounds) == 3
        third_round_contents = [m.get("content") for m in rounds[2]]
        assert any(isinstance(c, str) and "you already have that result above" in c
                   for c in third_round_contents)

    def test_different_tool_calls_are_not_flagged_as_repeats(self, tmp_path, monkeypatch):
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) == 1:
                return None, [{
                    "id": "c1", "type": "function",
                    "function": {"name": "search_drive_files", "arguments": json.dumps({"query": "a"})},
                }], None
            if len(rounds) == 2:
                return None, [{
                    "id": "c2", "type": "function",
                    "function": {"name": "search_drive_files", "arguments": json.dumps({"query": "b"})},
                }], None
            return "Done.", None, None

        async def fake_dispatch_tool_call(tc, root, show=False):
            return [{"role": "tool", "tool_call_id": tc["id"], "content": "some result"}]

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(assistant.cli_tools, "dispatch_tool_call", fake_dispatch_tool_call)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("Search two things.", "m", 100, noop, tmp_path))
        assert reply == "Done."
        third_round_contents = [m.get("content") for m in rounds[2]]
        assert not any(isinstance(c, str) and "you already have that result above" in c
                       for c in third_round_contents)


class TestHandleNudgesOnSearchDrift:
    """
    Regression: diagnosed live across real MCP challenge batches. First
    seen narrowly with search_github(search_type="code") retried 7-8x in
    a row for "find code examples of X" requests; then confirmed on
    search_web too -- a simple "find a popular library" question spiraled
    into 5 reworded search_web calls, each individually reasonable (never
    an exact repeat, so the duplicate-call nudge never caught it), and
    burned the whole round budget without ever stopping to answer.
    """

    def test_fourth_call_to_the_same_search_tool_forces_a_nudge(self, tmp_path, monkeypatch):
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) <= 4:
                return None, [{
                    "id": f"c{len(rounds)}", "type": "function",
                    "function": {"name": "search_web", "arguments": json.dumps(
                        {"query": f"attempt {len(rounds)}"})},
                }], None
            return "Here's the closest match I found.", None, None

        async def fake_dispatch_tool_call(tc, root, show=False):
            return [{"role": "tool", "tool_call_id": tc["id"], "content": "some unsatisfying result"}]

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(assistant.cli_tools, "dispatch_tool_call", fake_dispatch_tool_call)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("Find a popular library for X.", "m", 100, noop, tmp_path))
        assert reply == "Here's the closest match I found."
        # round 1-4: search_web calls (4th one triggers the nudge); round 5: final answer
        assert len(rounds) == 5
        fifth_round_contents = [m.get("content") for m in rounds[4]]
        assert any(isinstance(c, str) and "search_web calls" in c for c in fifth_round_contents)

    def test_different_search_tools_are_counted_separately(self, tmp_path, monkeypatch):
        """Two calls each to search_web and search_github (4 total, but
        never 4 of the SAME tool) should not trigger the drift nudge."""
        rounds = []
        tool_sequence = ["search_web", "search_web", "search_github", "search_github"]

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) <= 4:
                name = tool_sequence[len(rounds) - 1]
                args = {"query": "x"} if name == "search_web" else {"query": "x", "search_type": "code"}
                return None, [{
                    "id": f"c{len(rounds)}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }], None
            return "Found it.", None, None

        async def fake_dispatch_tool_call(tc, root, show=False):
            return [{"role": "tool", "tool_call_id": tc["id"], "content": "some result"}]

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(assistant.cli_tools, "dispatch_tool_call", fake_dispatch_tool_call)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("Find a library for X.", "m", 100, noop, tmp_path))
        assert reply == "Found it."
        fifth_round_contents = [m.get("content") for m in rounds[4]]
        assert not any(isinstance(c, str) and "calls on this topic" in c for c in fifth_round_contents)

    def test_drift_nudge_still_fires_when_the_tool_is_also_failing(self, tmp_path, monkeypatch):
        """
        Regression: diagnosed live -- asked for the latest Ubuntu LTS
        version, search_web kept hitting real HTTP errors on every reworded
        query. Because the failure nudge used to be an `elif` sibling of the
        drift nudge, a tool that fails AND drifts got only the generic
        "don't confabulate" message every round, forever -- never the
        "stop rephrasing" nudge -- and burned the whole round budget.
        """
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) <= 4:
                return None, [{
                    "id": f"c{len(rounds)}", "type": "function",
                    "function": {"name": "search_web", "arguments": json.dumps(
                        {"query": f"attempt {len(rounds)}"})},
                }], None
            return "I couldn't find reliable info on this.", None, None

        async def fake_dispatch_tool_call(tc, root, show=False):
            return [{"role": "tool", "tool_call_id": tc["id"], "content": "[search error: HTTP 403]"}]

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(assistant.cli_tools, "dispatch_tool_call", fake_dispatch_tool_call)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("Find the latest version of X.", "m", 100, noop, tmp_path))
        assert reply == "I couldn't find reliable info on this."
        fifth_round_contents = [m.get("content") for m in rounds[4]]
        assert any(isinstance(c, str) and "do not state a specific fact" in c for c in fifth_round_contents)
        assert any(isinstance(c, str) and "search_web calls" in c for c in fifth_round_contents)


class TestHandleHandlesReasoningStall:
    """
    Regression: diagnosed live -- a reasoning model narrated several
    "let me try X... let me try Y..." attempts without ever calling a
    tool, and _stream_llm's own stall detection correctly flagged this
    (stall_reason), but handle() used to discard that third return value
    entirely (`_`) and hand the whole narration dump straight back as the
    final reply -- which then got read aloud in full by the TTS ("it's
    speaking forever"). _stream_llm's own docstring says callers MUST
    treat a non-None stall_reason as needing a corrective nudge, never as
    a real answer.
    """

    def test_stalled_round_is_not_returned_as_the_final_answer(self, tmp_path, monkeypatch):
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) == 1:
                return "let me try X... let me try Y... let me try Z...", None, "rambling"
            return "Here's the real answer.", None, None

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("find my email", "m", 100, noop, tmp_path))
        assert reply == "Here's the real answer."
        assert len(rounds) == 2
        second_round_contents = [m.get("content") for m in rounds[1]]
        assert any(isinstance(c, str) and "didn't produce a real answer" in c
                   for c in second_round_contents)

    def test_repeated_stalls_force_a_short_direct_answer_demand(self, tmp_path, monkeypatch):
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) < 3:
                return "rambling narration again...", None, "rambling"
            return "Final short answer.", None, None

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("find my email", "m", 100, noop, tmp_path))
        assert reply == "Final short answer."
        assert len(rounds) == 3
        third_round_contents = [m.get("content") for m in rounds[2]]
        assert any(isinstance(c, str) and "Stop deliberating entirely" in c
                   for c in third_round_contents)

    def test_a_clean_tool_call_round_resets_the_stall_streak(self, tmp_path, monkeypatch):
        """A real tool-calling round in between two stalls must not let the
        streak carry over and trigger the 2nd-strike wording early."""
        rounds = []

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) == 1:
                return "rambling once...", None, "rambling"
            if len(rounds) == 2:
                return None, [{
                    "id": "c1", "type": "function",
                    "function": {"name": "search_web", "arguments": "{}"},
                }], None
            if len(rounds) == 3:
                return "rambling again...", None, "rambling"
            return "Done.", None, None

        async def fake_dispatch_tool_call(tc, root, show=False):
            return [{"role": "tool", "tool_call_id": tc["id"], "content": "some real result"}]

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(assistant.cli_tools, "dispatch_tool_call", fake_dispatch_tool_call)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("find my email", "m", 100, noop, tmp_path))
        assert reply == "Done."
        # round 4's messages must carry the FIRST-strike wording, not the
        # "stop deliberating entirely" 2nd-strike wording -- the tool-call
        # round in between reset the streak
        fourth_round_contents = [m.get("content") for m in rounds[3]]
        assert any(isinstance(c, str) and "didn't produce a real answer" in c
                   for c in fourth_round_contents)
        assert not any(isinstance(c, str) and "Stop deliberating entirely" in c
                       for c in fourth_round_contents)

    def test_a_good_answer_repeatedly_false_flagged_as_stalled_is_eventually_trusted(self, tmp_path, monkeypatch):
        """
        Regression: diagnosed live -- asked to list today's emails, round 2
        already produced a correct, complete answer, but _stream_llm's
        generic "repetition" detector (tuned for degenerate code-gen
        loops, not chatty list-style answers) false-positived on a real
        email list's naturally repeated structure (the same subject line
        recurring across several real emails). The stall-handling above
        used to discard and re-ask on EVERY stall_reason with no upper
        bound beyond MAX_ROUNDS, re-triggering the same false positive for
        6 more rounds -- 2.5 minutes -- before accidentally landing on a
        round that didn't trip it. The same good answer, repeated
        unchanged, must eventually just be trusted and returned.
        """
        rounds = []
        good_answer = "Here are the emails you received today:\n1. ...\n2. ...\n3. ..."

        async def fake_stream_llm(payload, printer=None):
            rounds.append([dict(m) for m in payload["messages"]])
            if len(rounds) == 1:
                return None, [{
                    "id": "c1", "type": "function",
                    "function": {"name": "search_web", "arguments": "{}"},
                }], None
            # every round after the tool call produces the SAME good
            # answer, but flagged as a false-positive "repetition" stall
            return good_answer, None, "repetition"

        async def fake_dispatch_tool_call(tc, root, show=False):
            return [{"role": "tool", "tool_call_id": tc["id"], "content": "some real result"}]

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)
        monkeypatch.setattr(assistant.cli_tools, "dispatch_tool_call", fake_dispatch_tool_call)

        async def noop(task):
            return ""

        reply = asyncio.run(assistant.handle("find my email", "m", 100, noop, tmp_path))
        assert reply == good_answer
        # tool-call round + at most 3 stalled rounds before the circuit
        # breaker trusts the (unchanged) good answer -- NOT all 8 of
        # MAX_ROUNDS
        assert len(rounds) <= 4
