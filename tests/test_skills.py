import asyncio

from cli import assistant, skills


def _write_skill(root, filename, *, name, description, triggers, applies_to, body="Do the thing."):
    (root / filename).write_text(
        "---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        f"triggers: {triggers}\n"
        f"applies_to: {applies_to}\n"
        "version: 1\n"
        "updated_at: 2026-12-21\n"
        "source_failure: test fixture\n"
        "---\n\n"
        f"{body}\n"
    )


class TestDiscoveryBlock:
    def test_lists_matching_skills_only(self, tmp_path):
        _write_skill(tmp_path, "a.md", name="a-skill", description="Does A",
                     triggers="alpha", applies_to="assistant")
        _write_skill(tmp_path, "b.md", name="b-skill", description="Does B",
                     triggers="beta", applies_to="squad:tester")

        block = skills.discovery_block("assistant", root=tmp_path)
        assert "a-skill" in block
        assert "Does A" in block
        assert "alpha" in block
        assert "b-skill" not in block

    def test_wildcard_applies_to_all_is_always_included(self, tmp_path):
        _write_skill(tmp_path, "u.md", name="universal", description="For everyone",
                     triggers="x", applies_to="all")
        block = skills.discovery_block("squad:scout", root=tmp_path)
        assert "universal" in block

    def test_no_applies_to_field_is_treated_as_universal(self, tmp_path):
        (tmp_path / "u.md").write_text(
            "---\nname: no-scope\ndescription: has no applies_to at all\ntriggers: x\n---\n\nBody.\n"
        )
        block = skills.discovery_block("assistant", root=tmp_path)
        assert "no-scope" in block

    def test_empty_when_no_skills_present(self, tmp_path):
        assert skills.discovery_block("assistant", root=tmp_path) == ""

    def test_skips_drafts_directory(self, tmp_path):
        drafts = tmp_path / "drafts"
        drafts.mkdir()
        _write_skill(drafts, "draft.md", name="draft-skill", description="Not live yet",
                     triggers="x", applies_to="assistant")
        assert skills.discovery_block("assistant", root=tmp_path) == ""

    def test_body_is_never_included_in_the_discovery_block(self, tmp_path):
        _write_skill(tmp_path, "a.md", name="a-skill", description="Does A",
                     triggers="alpha", applies_to="assistant",
                     body="SECRET_PROCEDURE_TEXT_NOT_FOR_DISCOVERY")
        block = skills.discovery_block("assistant", root=tmp_path)
        assert "SECRET_PROCEDURE_TEXT_NOT_FOR_DISCOVERY" not in block


class TestReadSkill:
    def test_returns_full_body(self, tmp_path):
        _write_skill(tmp_path, "a.md", name="a-skill", description="Does A",
                     triggers="alpha", applies_to="assistant", body="## Procedure\n1. Do A.")
        result = skills.read_skill("a-skill", root=tmp_path)
        assert "## Procedure" in result
        assert "Do A." in result

    def test_matches_by_filename_stem_when_no_name_field(self, tmp_path):
        (tmp_path / "stem-name.md").write_text("---\ndescription: x\n---\n\nBody text.\n")
        result = skills.read_skill("stem-name", root=tmp_path)
        assert "Body text." in result

    def test_missing_skill_returns_bracketed_error_not_an_exception(self, tmp_path):
        result = skills.read_skill("does-not-exist", root=tmp_path)
        assert result.startswith("[")
        assert "does-not-exist" in result

    def test_does_not_match_a_skill_staged_in_drafts(self, tmp_path):
        drafts = tmp_path / "drafts"
        drafts.mkdir()
        _write_skill(drafts, "draft.md", name="draft-skill", description="x",
                     triggers="x", applies_to="assistant")
        result = skills.read_skill("draft-skill", root=tmp_path)
        assert result.startswith("[")


class TestProposeSkillUpdate:
    def test_new_skill_is_written_as_a_draft_not_live(self, tmp_path):
        result = skills.propose_skill_update(
            "new-skill", "Does X", "x, y", "assistant", "## Procedure\n1. Do X.",
            "observed failure", root=tmp_path)
        assert "draft saved" in result
        assert (tmp_path / "drafts" / "new-skill.md").is_file()
        assert not (tmp_path / "new-skill.md").is_file()
        assert skills.read_skill("new-skill", root=tmp_path).startswith("[")

    def test_draft_is_stamped_with_version_and_source_failure(self, tmp_path):
        skills.propose_skill_update(
            "new-skill", "Does X", "x", "assistant", "- Body.",
            "something broke", root=tmp_path)
        text = (tmp_path / "drafts" / "new-skill.md").read_text()
        assert "version: 1" in text
        assert "something broke" in text

    def test_revising_an_existing_skill_bumps_version_and_does_not_dedup_reject(self, tmp_path):
        _write_skill(tmp_path, "a.md", name="a-skill", description="Does A",
                      triggers="alpha", applies_to="assistant")
        result = skills.propose_skill_update(
            "a-skill", "Does A better", "alpha", "assistant", "- Improved body.",
            "refinement", root=tmp_path)
        assert "revision of the existing skill" in result
        draft = (tmp_path / "drafts" / "a-skill.md").read_text()
        assert "version: 2" in draft
        # the live skill itself must be untouched until approval
        assert "Does A\n" in (tmp_path / "a.md").read_text() or "description: Does A" in (tmp_path / "a.md").read_text()

    def test_new_name_with_heavily_overlapping_triggers_is_refused(self, tmp_path):
        _write_skill(tmp_path, "a.md", name="a-skill", description="Does A",
                      triggers="alpha, beta, gamma", applies_to="assistant")
        result = skills.propose_skill_update(
            "a-skill-v2", "Does A again", "alpha, beta", "assistant", "- Body.",
            "thought this was new", root=tmp_path)
        assert result.startswith("[not saved")
        assert "a-skill" in result
        assert not (tmp_path / "drafts" / "a-skill-v2.md").is_file()

    def test_distinct_triggers_under_a_new_name_is_allowed(self, tmp_path):
        _write_skill(tmp_path, "a.md", name="a-skill", description="Does A",
                      triggers="alpha", applies_to="assistant")
        result = skills.propose_skill_update(
            "b-skill", "Does B", "beta, gamma", "assistant", "- Body.",
            "distinct new lesson", root=tmp_path)
        assert "draft saved" in result
        assert (tmp_path / "drafts" / "b-skill.md").is_file()

    def test_body_over_the_cap_is_rejected_for_a_new_skill(self, tmp_path):
        """Regression: skills get injected in full on every activation
        forever, so an unbounded body is a permanent, growing cost. A
        revision must be forced to actually condense, not just append."""
        too_long = "- " + "x" * (skills.MAX_SKILL_BODY_TOKENS * 4 + 4 - 2)
        result = skills.propose_skill_update(
            "new-skill", "Does X", "x", "assistant", too_long,
            "observed failure", root=tmp_path)
        assert result.startswith("[not saved")
        assert "condense" in result
        assert not (tmp_path / "drafts" / "new-skill.md").is_file()

    def test_body_over_the_cap_is_rejected_on_a_revision_too(self, tmp_path):
        _write_skill(tmp_path, "a.md", name="a-skill", description="Does A",
                      triggers="alpha", applies_to="assistant")
        too_long = "- " + "x" * (skills.MAX_SKILL_BODY_TOKENS * 4 + 4 - 2)
        result = skills.propose_skill_update(
            "a-skill", "Does A", "alpha", "assistant", too_long,
            "another incident", root=tmp_path)
        assert result.startswith("[not saved")
        assert not (tmp_path / "drafts" / "a-skill.md").is_file()

    def test_body_right_at_the_cap_is_accepted(self, tmp_path):
        exactly_at_cap = "- " + "x" * (skills.MAX_SKILL_BODY_TOKENS * 4 - 2)
        result = skills.propose_skill_update(
            "new-skill", "Does X", "x", "assistant", exactly_at_cap,
            "observed failure", root=tmp_path)
        assert "draft saved" in result

    def test_non_bulleted_prose_body_is_rejected(self, tmp_path):
        """Regression: per the user's explicit policy, skills must stay
        scannable -- prose paragraphs are rejected even well under the
        token cap, to force bullet-point formatting from the start."""
        prose = "This is a long prose paragraph explaining what to do, written as flowing sentences."
        result = skills.propose_skill_update(
            "new-skill", "Does X", "x", "assistant", prose,
            "observed failure", root=tmp_path)
        assert result.startswith("[not saved")
        assert "bullet" in result
        assert not (tmp_path / "drafts" / "new-skill.md").is_file()


class TestApproveSkillDraft:
    def test_promotes_new_skill_draft_to_live(self, tmp_path):
        skills.propose_skill_update(
            "new-skill", "Does X", "x", "assistant", "- Body text.",
            "observed failure", root=tmp_path)
        result = skills.approve_skill_draft("new-skill", root=tmp_path)
        assert "is now live" in result
        assert (tmp_path / "new-skill.md").is_file()
        assert not (tmp_path / "drafts" / "new-skill.md").exists()
        assert "Body text." in skills.read_skill("new-skill", root=tmp_path)

    def test_promotes_revision_over_the_original_file_in_place(self, tmp_path):
        _write_skill(tmp_path, "a.md", name="a-skill", description="Does A",
                      triggers="alpha", applies_to="assistant", body="- Old body.")
        skills.propose_skill_update(
            "a-skill", "Does A better", "alpha", "assistant", "- New body.",
            "refinement", root=tmp_path)
        skills.approve_skill_draft("a-skill", root=tmp_path)
        assert (tmp_path / "a.md").is_file()
        assert "New body." in skills.read_skill("a-skill", root=tmp_path)
        assert "version: 2" in (tmp_path / "a.md").read_text()

    def test_missing_draft_returns_bracketed_error(self, tmp_path):
        result = skills.approve_skill_draft("nope", root=tmp_path)
        assert result.startswith("[")


class TestAssistantSkillsWiring:
    def test_read_skill_tool_is_available_to_the_assistant(self):
        names = {t["function"]["name"] for t in assistant._ASSISTANT_TOOLS}
        assert "read_skill" in names

    def test_consolidation_tools_are_available_to_the_assistant(self):
        names = {t["function"]["name"] for t in assistant._ASSISTANT_TOOLS}
        assert "propose_skill_update" in names
        assert "approve_skill_draft" in names

    def test_discovery_block_is_injected_into_the_system_message(self, tmp_path, monkeypatch):
        _write_skill(tmp_path, "a.md", name="a-skill", description="Does A",
                     triggers="alpha", applies_to="assistant")
        monkeypatch.setattr(skills, "SKILLS_ROOT", tmp_path)

        captured = {}

        async def fake_stream_llm(payload, printer=None):
            captured["system"] = payload["messages"][0]["content"]
            return "ok", None, None

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)

        async def run_coding_task(task):
            return ""

        asyncio.run(assistant.handle("hello", "m", 100, run_coding_task, tmp_path))
        assert "a-skill" in captured["system"]
        assert "Does A" in captured["system"]

    def test_no_skills_present_still_produces_a_valid_system_message(self, tmp_path, monkeypatch):
        monkeypatch.setattr(skills, "SKILLS_ROOT", tmp_path)

        captured = {}

        async def fake_stream_llm(payload, printer=None):
            captured["system"] = payload["messages"][0]["content"]
            return "ok", None, None

        monkeypatch.setattr(assistant.coding_agent, "_stream_llm", fake_stream_llm)

        async def run_coding_task(task):
            return ""

        asyncio.run(assistant.handle("hello", "m", 100, run_coding_task, tmp_path))
        assert captured["system"].startswith(assistant._SYSTEM)
        assert "Today's date is" in captured["system"]
